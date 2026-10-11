"""Kaggle job: relabel MayaZ rows with an open-weight (Apache-2.0) teacher on free 2xT4 GPUs (V2.4).

Inputs (attached private dataset mayaz-relabel-input): requests.jsonl ({row_id, source, type, state, question,
options, gold, cand}), prompts.py (stdlib only, from src/mayaz/relabel), job.json:
  {"mode": "pilot" | "passA" | "passB" | "generate", "models": [{"id": HF repo, "backend": "vllm" | "hf"}, ...],
   "judge_n": 3, "judge_temp": 0.7, "judge_rows": <int, pilot only>}
pilot: every listed model scores all rows (pass A) and judges the first `judge_rows` rows (pass B), with timings.
passA / passB: the first model that loads runs the whole file.
generate: request lines are {row_id, messages} (built locally by mayaz.gen.pairs); one sample each at "gen_temp".
Outputs (/kaggle/working): <model-slug>_<A|B>.jsonl, errors_<slug>.jsonl, rec_<slug>.json, summary.json, env.log.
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
PREFILL = "Answer:"


def log(*a):
    print(f"[{time.time() - T0:7.0f}s]", *a, flush=True)


def sh(cmd, check=True):
    log("$", cmd)
    return subprocess.run(cmd, shell=True, check=check)


inp = os.environ.get("MAYAZ_INPUT") or os.path.dirname(glob.glob("/kaggle/input/**/requests.jsonl", recursive=True)[0])
sys.path.insert(0, inp)
import prompts  # noqa: E402

job = json.load(open(os.path.join(inp, "job.json")))
rows = [json.loads(line) for line in open(os.path.join(inp, "requests.jsonl"))]
mode = job["mode"]
log(f"mode={mode} rows={len(rows)} models={[m['id'] for m in job['models']]}")
sh(f"nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv > {WORK}/env.log", check=False)

CHILD = os.environ.get("MAYAZ_CHILD")  # each model runs in its own process (vLLM TP memory is not reliably freed)


def bootstrap_vllm():
    """kaggle-vllm 0.2.0 bootstraps upstream vLLM v0.18.1 (validated on Kaggle 2xT4); returns the env to run under."""
    try:
        sh(f'{sys.executable} -m pip install -q "kaggle-vllm[hub]==0.2.0" >> {WORK}/env.log 2>&1')
        sh(f"kaggle-vllm bootstrap --strict >> {WORK}/env.log 2>&1")
        out = subprocess.run("kaggle-vllm env", shell=True, capture_output=True, text=True, check=True).stdout
        env = dict(os.environ)
        for line in out.splitlines():
            line = line.removeprefix("export ").strip()
            if "=" in line:
                k, v = line.split("=", 1)
                env[k] = os.path.expandvars(v.strip().strip('"').strip("'"))
        subprocess.run([sys.executable, "-c", "import vllm; print(vllm.__version__)"], env=env, check=True)
        return env
    except Exception as e:  # recorded; models then use the hf backend if allowed
        log("vllm unavailable:", repr(e)[:500])
        return None


def ensure_vllm():
    return os.environ.get("MAYAZ_VLLM") == "1"


class VLLMTeacher:
    def __init__(self, model_id):
        from vllm import LLM
        self.llm = LLM(model=model_id, tensor_parallel_size=2, dtype="float16", enforce_eager=True,
                       disable_custom_all_reduce=True, enable_prefix_caching=True, max_model_len=4096,
                       gpu_memory_utilization=0.90, max_logprobs=40, download_dir="/kaggle/temp/hf")
        self.tok = self.llm.get_tokenizer()

    def chat(self, msgs, prefill=""):
        return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                            enable_thinking=False) + prefill

    def score(self, texts):
        from vllm import SamplingParams
        sp = SamplingParams(max_tokens=1, temperature=0.0, logprobs=40)
        outs = self.llm.generate(texts, sp, use_tqdm=False)
        return [{lp.decoded_token: lp.logprob for lp in o.outputs[0].logprobs[0].values()} for o in outs]

    def generate(self, texts, n, temp, max_tokens):
        from vllm import SamplingParams
        sp = SamplingParams(n=n, temperature=temp, max_tokens=max_tokens, seed=0)
        return [[c.text for c in o.outputs] for o in self.llm.generate(texts, sp, use_tqdm=False)]

    def close(self):
        del self.llm


class HFTeacher:
    """transformers fallback: fp16 weights split across both T4s; batched forward for scoring, sampling for B."""

    def __init__(self, model_id):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(model_id, cache_dir="/kaggle/temp/hf")
        self.tok.padding_side = "left"
        self.model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float16, device_map="auto",
                                                          cache_dir="/kaggle/temp/hf").eval()

    def chat(self, msgs, prefill=""):
        return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                            enable_thinking=False) + prefill

    def _batches(self, texts, budget=12000):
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

    def score(self, texts):
        torch, out = self.torch, [None] * len(texts)
        for b in self._batches(texts):
            enc = self.tok([texts[i] for i in b], return_tensors="pt", padding=True).to(self.model.device)
            with torch.no_grad():
                lp = torch.log_softmax(self.model(**enc).logits[:, -1].float(), -1)
            v, ix = lp.topk(40, -1)
            for r, i in enumerate(b):
                out[i] = {self.tok.decode([int(t)]): float(x) for t, x in zip(ix[r], v[r], strict=True)}
        return out

    def generate(self, texts, n, temp, max_tokens):
        torch, out = self.torch, [None] * len(texts)
        for b in self._batches(texts, budget=6000):
            enc = self.tok([texts[i] for i in b], return_tensors="pt", padding=True).to(self.model.device)
            with torch.no_grad():
                g = self.model.generate(**enc, do_sample=True, temperature=temp, max_new_tokens=max_tokens,
                                        num_return_sequences=n, pad_token_id=self.tok.pad_token_id)
            dec = self.tok.batch_decode(g[:, enc.input_ids.shape[1]:], skip_special_tokens=True)
            for r, i in enumerate(b):
                out[i] = dec[r * n:(r + 1) * n]
        return out

    def close(self):
        del self.model


class FakeTeacher:
    """Deterministic CPU stand-in for dry runs of the job plumbing (backend "fake")."""

    def chat(self, msgs, prefill=""):
        return msgs[-1]["content"] + prefill

    def score(self, texts):
        return [{" A": -0.5, " B": -1.5, " the": -3.0} for _ in texts]

    def generate(self, texts, n, temp, max_tokens):
        ok = '{"gold_defensible": "yes", "ambiguity": "none", "gold_issue": "none", "decision_rule": "r"}'
        if texts and "SEED:" in texts[0]:
            return [['[{"text": "a variant", "intended_label": "A", "edit_type": "keep"}]'] * n for _ in texts]
        return [[ok] * (n - 1) + ["not json"] for _ in texts]

    def close(self):
        pass


def load(spec):
    t = time.time()
    if spec["backend"] == "fake":
        return FakeTeacher(), "fake"
    if spec["backend"] == "vllm" and ensure_vllm():
        try:
            m = VLLMTeacher(spec["id"])
            log(f"loaded {spec['id']} (vllm) in {time.time() - t:.0f}s")
            return m, "vllm"
        except Exception as e:
            log(f"vllm load failed for {spec['id']}:", repr(e)[:800])
    if spec["backend"] == "vllm" and not spec.get("hf_ok", False):
        return None, None
    m = HFTeacher(spec["id"])
    log(f"loaded {spec['id']} (hf) in {time.time() - t:.0f}s")
    return m, "hf"


def pass_a(m, rs, out_path, errf, chunk=256):
    n, t = 0, time.time()
    with open(out_path, "w") as f:
        for s in range(0, len(rs), chunk):
            part = rs[s:s + chunk]
            texts, maps = [], []
            for r in part:
                for rev in (False, True):
                    msgs, mp = prompts.score_messages(r, r["cand"], rev)
                    texts.append(m.chat(msgs, PREFILL))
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


def pass_b(m, rs, out_path, errf, n_samples, temp, chunk=128):
    n, ok, t = 0, 0, time.time()
    with open(out_path, "w") as f:
        for s in range(0, len(rs), chunk):
            part = rs[s:s + chunk]
            texts = [m.chat(prompts.judge_messages(r, r["cand"])[0]) for r in part]
            gens = m.generate(texts, n_samples, temp, 200)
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


def pass_gen(m, rs, out_path, temp, chunk=128):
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


def run_child(spec):
    slug = spec["id"].split("/")[-1]
    rec = {"id": spec["id"]}
    try:
        m, backend = load(spec)
    except Exception as e:
        log(f"load failed for {spec['id']}:", repr(e)[:800])
        m, backend = None, None
    rec["backend"] = backend
    if m is not None:
        with open(f"{WORK}/errors_{slug}.jsonl", "w") as errf:
            if mode in ("pilot", "passA"):
                rec["passA"] = pass_a(m, rows, f"{WORK}/{slug}_A.jsonl", errf)
            if mode == "generate":
                rec["generate"] = pass_gen(m, rows, f"{WORK}/{slug}_G.jsonl", job.get("gen_temp", 0.9))
            if mode in ("pilot", "passB"):
                judge_rows = rows[: job.get("judge_rows", len(rows))] if mode == "pilot" else rows
                rec["passB"] = pass_b(m, judge_rows, f"{WORK}/{slug}_B.jsonl", errf, job.get("judge_n", 3),
                                      job.get("judge_temp", 0.7))
    json.dump(rec, open(f"{WORK}/rec_{slug}.json", "w"), indent=1)
    log(json.dumps(rec))


if CHILD is not None:
    run_child(job["models"][int(CHILD)])
    sys.exit(0)

venv = bootstrap_vllm() if any(m["backend"] == "vllm" for m in job["models"]) else None
summary = {"mode": mode, "vllm": venv is not None, "models": []}
for i, spec in enumerate(job["models"]):
    env = dict(venv or os.environ, MAYAZ_CHILD=str(i), MAYAZ_VLLM="1" if venv else "0")
    p = subprocess.run([sys.executable, os.path.abspath(__file__)], env=env)
    slug = spec["id"].split("/")[-1]
    rec_path = f"{WORK}/rec_{slug}.json"
    rec = json.load(open(rec_path)) if os.path.exists(rec_path) else {"id": spec["id"], "exit": p.returncode}
    summary["models"].append(rec)
    json.dump(summary, open(f"{WORK}/summary.json", "w"), indent=1)
    shutil.rmtree("/kaggle/temp/hf", ignore_errors=True)  # free disk before the next model
    if mode != "pilot" and rec.get("backend"):
        break
log("done", json.dumps(summary))
