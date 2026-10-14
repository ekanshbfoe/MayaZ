# V2 17M research program (human-owned; doc/rules/v2.md, PLAN.md)

- **Tier:** 17M only. Backbone `jhu-clsp/ettin-encoder-17m`, Step 0 for every candidate (fresh head, no MayaZ checkpoint).
- **Data:** `data/mayaz_v2_17m` (`scripts/build_v2_17m.py --exact`): exactly 50,000 items, the cap.
- **Selection:** Gate 1 (`data/gate1`, `src/mayaz/eval/gate1.py`) → Gate 2 JevBench public (setting C) → ratchet (`scripts/ratchet.py`) against M_{N-1}. Diagnose halves are reported only at milestones; sealed halves are opened once, at the end.
- **Baseline:** M0 = shipped V1 17M (`doc/runs/v2_17m_M0.json`). JevBench public .424.
- **Noise floor:** the spread of the 3 M1 seeds (generation g1) per Gate 1 slice. It is written to `noise_floor.json` and used by the ratchet.
- **Budget:** at most 10 GPU-h per account-week. When the current account runs out, pause and ask for the next account.
- **On FAIL:** a `FAIL:` commit, weights archived to `runs/failed_experiments/model_<cid>_<UTC>/`, and the next candidate starts again from Step 0.
- **No stopping** while the Dynamic Failure Discovery & Anti-Plateau Protocol (PLAN.md) applies. After 3 failed generations in a row, the bilevel outer loop starts.
- **Reserve:** HANS train, for the anti-plateau protocol if the lexical-overlap bias persists.
