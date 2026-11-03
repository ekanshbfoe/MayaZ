"""Gen 4 teacher scorer (32M roadmap §1.2 D5) in its own vLLM venv: raw-completion letter readout, prefill only.

For each item and each shift (letters.shifts) one prompt ending in "Answer: (" is scored with one token restricted to
the K option letters (allowed_token_ids); the K returned log-probabilities are written as they are (renormalised over
the letters locally). Content-free prompts (letters.content_free_prompts) are scored for every (question, K) in the
set. Calibration, aggregation and the gate run locally (scripts/teacher32_gate.py). Output, appended per chunk:
WORK/raw.jsonl {id, k, s, lp[K]}, WORK/cf.jsonl {question, k, variant, lp[K]}, WORK/stats.json.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import letters as L  # noqa: E402  (shipped flat next to this file)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--tp", type=int, default=2)
    ap.add_argument("--gpu-mem", type=float, default=0.90)
    ap.add_argument("--max-len", type=int, default=2048)
    ap.add_argument("--chunk", type=int, default=512)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    work = Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    items = [json.loads(x) for x in open(a.items)]
    items = items[:a.limit] if a.limit else items
    t0 = time.time()
    import vllm
    from vllm import LLM, SamplingParams
    llm = LLM(model=a.model, quantization="awq", dtype="half", tensor_parallel_size=a.tp, max_model_len=a.max_len,
              gpu_memory_utilization=a.gpu_mem, max_logprobs=L.K_MAX, enforce_eager=True, seed=0,
              disable_custom_all_reduce=True, enable_prefix_caching=True)
    tok = llm.get_tokenizer()
    base = tok.encode("Answer: (", add_special_tokens=False)
    ids = []
    for c in L.LETTERS:  # the letter must be exactly one token right after "(" in this context
        e = tok.encode("Answer: (" + c, add_special_tokens=False)
        assert e[:len(base)] == base and len(e) == len(base) + 1, (c, e, base)
        ids.append(e[-1])
    assert len(set(ids)) == len(ids)
    t_load = time.time() - t0
    jobs = [("raw", {"id": it["id"], "k": len(it["options"]), "s": s}, L.prompt(it, s))
            for it in items for s in L.shifts(len(it["options"]))]
    qk = sorted({(it["question"], len(it["options"])) for it in items})
    jobs += [("cf", {"question": q, "k": k, "variant": v}, p)
             for q, k in qk for v, p in zip(L.CONTENT_FREE, L.content_free_prompts(q, k), strict=True)]
    n_tok, done, outf = 0, 0, {n: open(work / f"{n}.jsonl", "w") for n in ("raw", "cf")}
    for c0 in range(0, len(jobs), a.chunk):
        chunk = jobs[c0:c0 + a.chunk]
        sps = [SamplingParams(max_tokens=1, temperature=0.0, logprobs=m["k"], allowed_token_ids=ids[:m["k"]])
               for _, m, _ in chunk]
        outs = llm.generate([p for _, _, p in chunk], sps, use_tqdm=False)
        for (kind, m, _), o in zip(chunk, outs, strict=True):
            lp = {t: v.logprob for t, v in o.outputs[0].logprobs[0].items()}
            missing = [j for j in range(m["k"]) if ids[j] not in lp]
            assert not missing, (m, missing)  # restricted to K letters with logprobs=K: every letter is returned
            outf[kind].write(json.dumps({**m, "lp": [round(lp[ids[j]], 6) for j in range(m["k"])]}) + "\n")
            n_tok += len(o.prompt_token_ids)
        for f in outf.values():
            f.flush()
        done += len(chunk)
        el = time.time() - t0 - t_load
        print(f"[score] {done}/{len(jobs)} prompts, {n_tok / el:.0f} tok/s, {el / 60:.1f} min", flush=True)
    t_gen = time.time() - t0 - t_load
    stats = {"items": len(items), "prompts": len(jobs), "cf_prompts": sum(j[0] == "cf" for j in jobs),
             "prompt_tokens": n_tok, "load_s": round(t_load), "score_s": round(t_gen),
             "tokens_per_s": round(n_tok / t_gen, 1), "prompts_per_s": round(len(jobs) / t_gen, 2),
             "vllm": vllm.__version__, "letter_ids": ids}
    (work / "stats.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats), flush=True)


if __name__ == "__main__":
    main()
