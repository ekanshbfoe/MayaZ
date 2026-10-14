---
name: mayaz-export-publish
description: End-to-end MayaZ release path — export a checkpoint to ONNX, quantize, pass the parity gates, benchmark under 512 MB / 0.1 vCPU, package with model cards and SHA256SUMS, then (only after the user confirms) publish to the GitHub release and Hugging Face. Use when a model or temperature file is going to leave the lab.
---

# MayaZ export, quantize and publish

Steps 1–3 follow `mayaz-onnx-int8-export` and `mayaz-lean-deploy` exactly; this skill chains them and adds packaging and publishing.

## 1. Export + quantize (Kaggle or a machine with RAM; not this 3.7 GB box for 68M)
```bash
python scripts/export_onnx.py --ckpt CKPT --out artifacts/onnx_<tier> --n 1000 [--embed8]
```
Gates (from `export_report.json`): fp32 vs torch argmax 100% and max |Δlogit| < 1e-3; INT8 vs torch ≥ 95% (hard), vs fp32 ≥ 99% target, mean |Δp(max)| < 0.02, accuracy within 0.5 pt, file < 150 MB. `--embed4` fails parity on every tier in V1: don't ship it. Never use `quantize_dynamic`.

## 2. Temperatures on the served file → `mayaz-calibration-fit`.

## 3. Bench under the real limit
`scripts/bench_server.py` in `docker --cpus=0.1 -m 512m`: p50/p95 per bucket, peak RSS ≤ 400 MB with the memory guard (tokenizer before session, mmap threshold + `malloc_trim`, arena off, `MAYAZ_MAX_TOKENS` 1536 for 17M, 1024 for 32M/68M). Update `server/DEPLOY_REPORT.md`. Then run `mayaz-eval-gate` on the served variant.

## 4. Package (lab, private)
```bash
python scripts/package_release.py --spec doc/release/family.json --out release
```
It audits: no eval-only NC dataset names outside `EVAL_ONLY_NOTE`, no `*.jsonl`. Additionally, before anything public:
- Model cards: only held-out test, typed-decisions, calib-holdout ECE, shuffle flips, injection detection, speed/memory. **No** rows that mix in AG News / SST-5 / DAIR Emotion / ContractNLI, no pressure-set or sealed-half numbers, no per-item dumps.
- Leak scan of everything to be uploaded: grep for `ekanshff4`, tokens (`hf_`, `ghp_`, `github_pat_`, `KGAT`), `/home/red`, `oceanhave`, NC dataset names, `gazelle93` raw text.
- LICENSE "Copyright (c) 2026 ACL Research", MIT.
- Recompute `SHA256SUMS`; the served-file hashes must equal `server/app/models.json` in `public_export/`.

## 5. Publish — STOP and ask the user first (outward-facing)
Show: what changes, version tag, files and sizes, hashes, card diff. After an explicit yes:
- Public code goes through `public_export/` (its own git, remote `acl-research/MayaZ`). The lab repo `ekanshbfoe/MayaZ` stays **private**; never change its visibility, never push lab branches there.
- Commits: atomic, author `ekanshbfoe`, **no Co-Authored-By / Claude-Session trailers**.
- GitHub: `gh release create vX.Y.Z --repo acl-research/MayaZ ...` with staged hard links (`runs/release_v1/` pattern). Never overwrite an existing tag's assets; ship a new version.
- Hugging Face: `runs/upload_hf.py` pattern → `acl-research/MayaZ-{17M,32M,68M}`, ONNX only (no safetensors) unless the user decides otherwise.
- V2 work from `v2-research` is never published from the lab (no HF, no Render) without a separate user go.

## 6. Verify after publishing
Tokenless `curl -fL` of each release asset and `hf_hub_download` of each served file → sha256 equals `models.json`; HF `resolve/main/tokenizer.json` has CORS; fresh clone of `public_export` passes `pytest -q` and `ruff check .`; lab repo still PRIVATE.
