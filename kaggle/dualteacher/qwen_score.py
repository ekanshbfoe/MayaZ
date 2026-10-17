"""Phase 1b Qwen2.5-14B-Instruct-AWQ scoring on one GPU, in its own vLLM venv (the DeBERTa process keeps its torch).

Each item (HelpSteer2 and base BoolQ items whose teachers include "qwen", plus the BoolQ agreement suite) gets the
standard and the negated prompt (prompts.prompt_pair); the two share the context, so prefix caching computes it once.
No generation: one token restricted to the Yes / No spellings (allowed_token_ids), whose renormalised
log-probabilities give z = logsumexp(Yes) - logsumexp(No) per prompt; renormalising over a subset leaves this
difference equal to the unrestricted one, and it never falls outside a top-k. Calibration (negation combine, bias,
temperature) happens locally.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
try:  # the kernel ships the shared modules flat next to this file; locally they live in mayaz.teachers
    from prompts import SYSTEM, prompt_pair
except ImportError:
    from mayaz.teachers.prompts import SYSTEM, prompt_pair

YES, NO = ("Yes", " Yes", "YES", "yes"), ("No", " No", "NO", "no")


def _jsonl(p: Path) -> list[dict]:
    return [json.loads(x) for x in open(p) if x.strip()]


def _lse(xs: list[float]) -> float:
    m = max(xs)
    return m + math.log(sum(math.exp(x - m) for x in xs))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--work", required=True)
    a = ap.parse_args()
    inp, work = Path(a.input), Path(a.work)
    job = json.loads((inp / "job.json").read_text())
    q = job["qwen"]
    rows = [{**r, "set": "items"} for r in _jsonl(inp / "items.jsonl") if "qwen" in r["teachers"]]
    rows += [{**r, "set": "agree_boolq"} for r in _jsonl(inp / "agree_boolq.jsonl")]
    if job.get("smoke"):
        rows = [r for r in rows if r["set"] == "items"][:q["smoke_n"]] + \
            [r for r in rows if r["set"] == "agree_boolq"][:q["smoke_n"]]
    t0 = time.time()
    import vllm
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    tok = AutoTokenizer.from_pretrained(job["qwen_dir"])
    prompts = []
    for r in rows:
        for p in prompt_pair(r):
            prompts.append(tok.apply_chat_template([{"role": "system", "content": SYSTEM},
                                                    {"role": "user", "content": p}],
                                                   tokenize=False, add_generation_prompt=True))
    lens = [len(tok(p)["input_ids"]) for p in prompts]
    max_len = min(q["max_model_len_cap"], max(q["max_model_len"], max(lens) + 16))
    def single(words):  # the one-token spellings of a word
        return {t[0] for w in words if len(t := tok.encode(w, add_special_tokens=False)) == 1}
    yes_ids, no_ids = single(YES), single(NO)
    assert yes_ids and no_ids and not yes_ids & no_ids, (yes_ids, no_ids)
    kw = {"model": job["qwen_dir"], "quantization": "awq", "dtype": "half", "max_model_len": max_len,
          "gpu_memory_utilization": q["gpu_mem"], "max_num_seqs": q["max_num_seqs"], "seed": 0}
    prefix = True
    try:
        llm = LLM(**kw, enable_prefix_caching=True)
    except Exception as e:  # prefix caching unsupported on this GPU / version: same scores, slower
        print(f"prefix caching unavailable ({e!r}); retrying without", flush=True)
        prefix = False
        llm = LLM(**kw)
    t_load = time.time() - t0
    allowed = sorted(yes_ids | no_ids)
    outs = llm.generate(prompts, SamplingParams(max_tokens=1, temperature=0.0, logprobs=len(allowed),
                                                allowed_token_ids=allowed))
    t_gen = time.time() - t0 - t_load
    res, bounded = [], 0
    for j, r in enumerate(rows):
        zs, flag = [], False
        for o in outs[2 * j:2 * j + 2]:
            lp = {tid: v.logprob for tid, v in o.outputs[0].logprobs[0].items()}
            floor = min(lp.values())
            y = [lp[i] for i in yes_ids if i in lp]
            n = [lp[i] for i in no_ids if i in lp]
            flag |= not y or not n
            zs.append((_lse(y) if y else floor) - (_lse(n) if n else floor))
        bounded += flag
        res.append({"id": r["id"], "set": r["set"], "task": r.get("task"), "z_std": round(zs[0], 5),
                    "z_neg": round(zs[1], 5), "bounded": flag})
    (work / "qwen_raw.jsonl").write_text("".join(json.dumps(x) + "\n" for x in res))
    stats = {"rows": len(rows), "prompts": len(prompts), "prompt_tokens": sum(lens), "max_prompt_len": max(lens),
             "max_model_len": max_len, "prefix_caching": prefix, "bounded_rows": bounded, "load_s": round(t_load, 1),
             "score_s": round(t_gen, 1), "prompts_per_s": round(len(prompts) / t_gen, 2),
             "tokens_per_s": round(sum(lens) / t_gen, 1), "vllm": vllm.__version__,
             "yes_ids": sorted(yes_ids), "no_ids": sorted(no_ids)}
    (work / "qwen.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats), flush=True)


if __name__ == "__main__":
    main()
