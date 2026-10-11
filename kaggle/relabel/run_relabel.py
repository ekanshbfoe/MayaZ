"""Kaggle job: relabel MayaZ rows with an open-weight (Apache-2.0) teacher on free 2xT4 GPUs (V2.4).

Inputs (attached private dataset mayaz-relabel-input): requests.jsonl, prompts.py (stdlib only, from
src/mayaz/relabel) and job.json:
  {"mode": "pilot" | "passA" | "passB" | "generate" | "diagnose",
   "models": [{"id": HF repo, "backend": "hf" | "fake", "quant": null | "nf4" | "int8", "compute": "fp16" | "fp32"}],
   "judge_n": 3, "judge_temp": 0.7, "judge_rows": <int, pilot only>, "gen_temp": 0.9}
Request lines: pass A/B {row_id, source, type, state, question, options, gold, cand}; generate {row_id, messages}.
diagnose: raw greedy answers + letter distributions at batch 1, batched, and batched with explicit position ids.
pilot: every listed model scores all rows (pass A) and judges the first `judge_rows` rows (pass B), with timings.
passA / passB / generate: the first model that loads runs the whole file.
Backend: transformers, weights split across both T4s (device_map="auto"), optional bitsandbytes 4/8-bit. Pass A
reads the exact next-token logprob of every option letter from the full vocabulary. vLLM is not used: the
kaggle-vllm 0.2.0 T4 profile pins torch 2.10.0 and the current Kaggle image ships 2.11.0.
Each model runs in its own process so GPU memory is fully released between models.
Outputs (/kaggle/working): <slug>_<A|B|G>.jsonl, errors_<slug>.jsonl, rec_<slug>.json, summary.json, env.log.
Pass A rows: {row_id, probs: {key: p}, fwd, rev, coverage}. Pass B rows: {row_id, judgements: [..], raw_failed}.
"""
import glob
import json
import os
import shutil
import subprocess
import sys
import time

T0 = time.time()
WORK = os.environ.get("MAYAZ_WORK", "/kaggle/working")
TIME_BUDGET_S = 11 * 3600
CHILD = os.environ.get("MAYAZ_CHILD")


def log(*a):
    print(f"[{time.time() - T0:7.0f}s]", *a, flush=True)


def sh(cmd, check=True):
    log("$", cmd)
    return subprocess.run(cmd, shell=True, check=check)


inp = os.environ.get("MAYAZ_INPUT") or os.path.dirname(
    glob.glob("/kaggle/input/**/requests.jsonl", recursive=True)[0])
sys.path.insert(0, inp)
import prompts  # noqa: E402

job = json.load(open(os.path.join(inp, "job.json")))
rows = [json.loads(line) for line in open(os.path.join(inp, "requests.jsonl"))]
mode = job["mode"]


def _slug(spec):
    return (spec["id"].split("/")[-1] + (f"-{spec['quant']}" if spec.get("quant") else "")
            + ("-fp32" if spec.get("compute") == "fp32" else ""))


class HFTeacher:
    def __init__(self, spec):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(spec["id"], cache_dir="/kaggle/temp/hf")
        self.tok.padding_side = "left"
        dt = torch.float32 if spec.get("compute") == "fp32" else torch.float16
        kw = {"torch_dtype": dt, "device_map": "auto", "cache_dir": "/kaggle/temp/hf"}
        if spec.get("compute") == "fp32":  # spread fp32 embeddings / lm_head over both T4s instead of piling on one
            kw["max_memory"] = {0: "12GiB", 1: "12GiB"}
        if spec.get("quant") == "nf4":
            kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                           bnb_4bit_compute_dtype=dt)
        elif spec.get("quant") == "int8":
            kw["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
        self.model = AutoModelForCausalLM.from_pretrained(spec["id"], **kw).eval()
        self.letter_ids = {}  # letter -> token ids of its spellings ("A", " A")
        for L in prompts.LETTERS:
            ids = set()
            for s in (L, " " + L):
                t = self.tok.encode(s, add_special_tokens=False)
                if len(t) == 1:
                    ids.add(t[0])
            self.letter_ids[L] = sorted(ids)

    def chat(self, msgs):
        return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)

    def _batches(self, texts, budget):
        lens = [len(self.tok(t).input_ids) for t in texts]
        order = sorted(range(len(texts)), key=lambda i: lens[i])
        cur, mx = [], 0
        for i in order:
            if cur and max(mx, lens[i]) * (len(cur) + 1) > budget:
                yield cur
                cur, mx = [], 0
            cur.append(i)
            mx = max(mx, lens[i])
        if cur:
            yield cur

    def score(self, texts, budget=12000, positions=True):
        """{letter: logprob of the most likely spelling} at the first answer token, from the full vocabulary.
        Left padding (set in __init__) keeps every row's last prompt token at index -1; positions=True also passes
        position ids counted from each row's first real token. Only the last position's logits are computed."""
        torch, out = self.torch, [None] * len(texts)
        for b in self._batches(texts, budget):
            enc = self.tok([texts[i] for i in b], return_tensors="pt", padding=True).to(self.model.device)
            kw = {"logits_to_keep": 1}
            if positions:
                kw["position_ids"] = (enc.attention_mask.long().cumsum(-1) - 1).clamp(min=0)
            with torch.no_grad():
                lp = torch.log_softmax(self.model(**enc, **kw).logits[:, -1].float(), -1).cpu()
            for r, i in enumerate(b):
                out[i] = {L: max(float(lp[r, t]) for t in ids) for L, ids in self.letter_ids.items() if ids}
        return out

    def generate(self, texts, n, temp, max_tokens):
        torch, out = self.torch, [None] * len(texts)
        for b in self._batches(texts, 6000):
            enc = self.tok([texts[i] for i in b], return_tensors="pt", padding=True).to(self.model.device)
            with torch.no_grad():
                g = self.model.generate(**enc, do_sample=True, temperature=temp, max_new_tokens=max_tokens,
                                        num_return_sequences=n, pad_token_id=self.tok.pad_token_id)
            dec = self.tok.batch_decode(g[:, enc.input_ids.shape[1]:], skip_special_tokens=True)
            for r, i in enumerate(b):
                out[i] = dec[r * n:(r + 1) * n]
        return out


class FakeTeacher:
    """Deterministic CPU stand-in for dry runs of the job plumbing (backend "fake")."""

    def chat(self, msgs):
        return msgs[-1]["content"]

    def score(self, texts):
        return [{"A": -0.5, "B": -1.5} for _ in texts]

    def generate(self, texts, n, temp, max_tokens):
        if texts and "SEED:" in texts[0]:
            return [['[{"text": "a variant", "intended_label": "A", "edit_type": "keep"}]'] * n for _ in texts]
        ok = '{"gold_defensible": "yes", "ambiguity": "none", "gold_issue": "none", "decision_rule": "r"}'
        return [[ok] * (n - 1) + ["not json"] for _ in texts]


def load(spec):
    t = time.time()
    m = FakeTeacher() if spec["backend"] == "fake" else HFTeacher(spec)
    log(f"loaded {spec['id']} ({spec['backend']}, quant={spec.get('quant')}) in {time.time() - t:.0f}s")
    return m


def pass_a(m, rs, out_path, errf, chunk=256):
    n, t = 0, time.time()
    with open(out_path, "w") as f:
        for s in range(0, len(rs), chunk):
            part = rs[s:s + chunk]
            texts, maps = [], []
            for r in part:
                for rev in (False, True):
                    msgs, mp = prompts.score_messages(r, r["cand"], rev)
                    texts.append(m.chat(msgs))
                    maps.append(mp)
            tops = m.score(texts)
            for j, r in enumerate(part):
                try:
                    a = prompts.dist_from_logprobs(tops[2 * j], maps[2 * j])
                    b = prompts.dist_from_logprobs(tops[2 * j + 1], maps[2 * j + 1])
                    probs = {k: (a["probs"][k] + b["probs"][k]) / 2 for k in r["cand"]}
                    f.write(json.dumps({"row_id": r["row_id"], "probs": probs, "fwd": a["probs"], "rev": b["probs"],
                                        "coverage": min(a["coverage"], b["coverage"])}) + "\n")
                    n += 1
                except Exception as e:
                    errf.write(json.dumps({"row_id": r["row_id"], "pass": "A", "error": repr(e)[:300]}) + "\n")
            f.flush()
            log(f"pass A {n}/{len(rs)} {n / (time.time() - t):.2f} rows/s")
            if time.time() - T0 > TIME_BUDGET_S:
                log("time budget reached")
                break
    return {"rows": n, "seconds": round(time.time() - t, 1)}


def pass_b(m, rs, out_path, n_samples, temp, chunk=128):
    n, ok, t = 0, 0, time.time()
    with open(out_path, "w") as f:
        for s in range(0, len(rs), chunk):
            part = rs[s:s + chunk]
            gens = m.generate([m.chat(prompts.judge_messages(r, r["cand"])[0]) for r in part], n_samples, temp, 200)
            for r, g in zip(part, gens, strict=True):
                js, bad = [], 0
                for txt in g:
                    try:
                        js.append(prompts.parse_judge(txt))
                    except Exception:
                        bad += 1
                ok += len(js)
                f.write(json.dumps({"row_id": r["row_id"], "judgements": js, "raw_failed": bad}) + "\n")
                n += 1
            f.flush()
            log(f"pass B {n}/{len(rs)} parse {ok}/{n * n_samples}")
            if time.time() - T0 > TIME_BUDGET_S:
                log("time budget reached")
                break
    return {"rows": n, "parsed": ok, "samples": n * n_samples, "seconds": round(time.time() - t, 1)}


def pass_gen(m, rs, out_path, temp, chunk=64):
    n, t = 0, time.time()
    with open(out_path, "w") as f:
        for s in range(0, len(rs), chunk):
            part = rs[s:s + chunk]
            gens = m.generate([m.chat(r["messages"]) for r in part], 1, temp, 900)
            for r, g in zip(part, gens, strict=True):
                f.write(json.dumps({"row_id": r["row_id"], "text": g[0]}, ensure_ascii=False) + "\n")
                n += 1
            f.flush()
            log(f"generate {n}/{len(rs)} ({time.time() - t:.0f}s)")
            if time.time() - T0 > TIME_BUDGET_S:
                log("time budget reached")
                break
    return {"rows": n, "seconds": round(time.time() - t, 1)}


def diagnose(m, rs, out_path):
    """Raw answers and letter distributions under batching / position-id variants (and compute dtype per spec)."""
    torch = m.torch
    res = []
    texts, maps = [], []
    for r in rs:
        msgs, mp = prompts.score_messages(r, r["cand"], False)
        texts.append(m.chat(msgs))
        maps.append(mp)
    variants = {"b1": m.score(texts, budget=1, positions=False),
                "batched": m.score(texts, budget=12000, positions=False),
                "batched_pos": m.score(texts, budget=12000, positions=True)}
    for i, (r, t, mp) in enumerate(zip(rs, texts, maps, strict=True)):
        enc = m.tok(t, return_tensors="pt").to(m.model.device)
        with torch.no_grad():
            g = m.model.generate(**enc, do_sample=False, max_new_tokens=12, pad_token_id=m.tok.pad_token_id)
            lp = torch.log_softmax(m.model(**enc, logits_to_keep=1).logits[0, -1].float(), -1)
        top = lp.topk(8)
        rec = {"row_id": r["row_id"], "source": r["source"], "gold": r["gold"],
               "gold_letter": next(L for L, k in mp.items() if k == r["gold"]),
               "raw": m.tok.decode(g[0, enc.input_ids.shape[1]:]),
               "top_tokens": [(m.tok.decode([int(j)]), round(float(v), 3))
                              for v, j in zip(top.values, top.indices, strict=True)],
               "nan": bool(torch.isnan(lp).any()), "prompt_tail": t[-160:]}
        for name, sc in variants.items():
            d = prompts.dist_from_logprobs(sc[i], mp)
            rec[name] = {"top": max(d["probs"], key=d["probs"].get), "p_top": round(max(d["probs"].values()), 3)}
        res.append(rec)
        log(json.dumps({k: rec[k] for k in ("row_id", "gold", "gold_letter", "raw", "top_tokens")}))
    # plain prompt: one user turn, input first, options after, letter only
    plain_texts, plain_maps = [], []
    for r in rs:
        msgs, mp = prompts.score_messages(r, r["cand"], False)
        body = msgs[1]["content"]
        q, rest = body.split("\n\nOPTIONS:\n", 1)
        opts, rest = rest.split("\n\nINPUT:\n", 1)
        inp_text = rest.split("\n\nReply with", 1)[0]
        user = (f"{msgs[0]['content']}\n\nINPUT:\n{inp_text}\n\n{q}\n\nOPTIONS:\n{opts}\n\n"
                "Answer with the letter of the correct option only.")
        plain_texts.append(m.chat([{"role": "user", "content": user}]))
        plain_maps.append(mp)
    plain = m.score(plain_texts, budget=1, positions=False)
    for i, x in enumerate(res):
        d = prompts.dist_from_logprobs(plain[i], plain_maps[i])
        x["plain"] = {"top": max(d["probs"], key=d["probs"].get), "p_top": round(max(d["probs"].values()), 3)}
    variants["plain"] = plain
    # thinking enabled on a few rows: the reasoning shows which options the model believes it was given
    think = []
    for r in rs[-6:]:
        msgs, _ = prompts.score_messages(r, r["cand"], False)
        t = m.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True)
        enc = m.tok(t, return_tensors="pt").to(m.model.device)
        with torch.no_grad():
            g = m.model.generate(**enc, do_sample=False, max_new_tokens=700, pad_token_id=m.tok.pad_token_id)
        think.append({"row_id": r["row_id"], "gold": r["gold"], "text": m.tok.decode(g[0, enc.input_ids.shape[1]:])})
        log("THINK", json.dumps(think[-1])[:3000])
    log("FULL PROMPT", json.dumps(texts[-1]))
    summ = {name: sum(x[name]["top"] == x["gold"] for x in res) / len(res) for name in variants}
    summ["raw_starts_with_gold_letter"] = sum(x["raw"].strip().startswith(x["gold_letter"]) for x in res) / len(res)
    json.dump({"summary": summ, "rows": res, "think": think, "full_prompt": texts[-1],
               "plain_prompt": plain_texts[-1]}, open(out_path, "w"), indent=1)
    log("diagnose summary", json.dumps(summ))
    return summ


def run_child(spec):
    slug = _slug(spec)
    rec = {"id": spec["id"], "quant": spec.get("quant"), "compute": spec.get("compute", "fp16")}
    try:
        m = load(spec)
    except Exception as e:
        log(f"load failed for {spec['id']}:", repr(e)[:1500])
        rec["load_error"] = repr(e)[:1500]
        m = None
    if m is not None:
        with open(f"{WORK}/errors_{slug}.jsonl", "w") as errf:
            if mode == "diagnose":
                rec["diagnose"] = diagnose(m, rows, f"{WORK}/{slug}_D.json")
            if mode in ("pilot", "passA"):
                rec["passA"] = pass_a(m, rows, f"{WORK}/{slug}_A.jsonl", errf)
            if mode == "generate":
                rec["generate"] = pass_gen(m, rows, f"{WORK}/{slug}_G.jsonl", job.get("gen_temp", 0.9))
            if mode in ("pilot", "passB"):
                judge_rows = rows[: job.get("judge_rows", len(rows))] if mode == "pilot" else rows
                rec["passB"] = pass_b(m, judge_rows, f"{WORK}/{slug}_B.jsonl", job.get("judge_n", 3),
                                      job.get("judge_temp", 0.7))
    json.dump(rec, open(f"{WORK}/rec_{slug}.json", "w"), indent=1)
    log(json.dumps(rec))


if CHILD is not None:
    run_child(job["models"][int(CHILD)])
    sys.exit(0)

log(f"mode={mode} rows={len(rows)} models={job['models']}")
sh(f"nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv > {WORK}/env.log", check=False)
if any(m.get("quant") for m in job["models"]):
    sh(f'{sys.executable} -m pip install -q "bitsandbytes>=0.45" >> {WORK}/env.log 2>&1')
sh(f"{sys.executable} -c 'import torch, transformers; print(torch.__version__, transformers.__version__)' "
   f">> {WORK}/env.log 2>&1", check=False)
summary = {"mode": mode, "models": []}
for i, spec in enumerate(job["models"]):
    p = subprocess.run([sys.executable, os.path.abspath(__file__)], env=dict(os.environ, MAYAZ_CHILD=str(i)))
    slug = _slug(spec)
    rec_path = f"{WORK}/rec_{slug}.json"
    rec = json.load(open(rec_path)) if os.path.exists(rec_path) else {"id": spec["id"], "exit": p.returncode}
    summary["models"].append(rec)
    json.dump(summary, open(f"{WORK}/summary.json", "w"), indent=1)
    shutil.rmtree("/kaggle/temp/hf", ignore_errors=True)  # free disk before the next model
    if mode not in ("pilot", "diagnose") and "load_error" not in rec and rec.get("exit") is None:
        break
log("done", json.dumps(summary))
