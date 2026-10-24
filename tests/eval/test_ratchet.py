"""scripts/ratchet.py: criterion logic."""
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("ratchet", ROOT / "scripts" / "ratchet.py")
R = importlib.util.module_from_spec(spec)
spec.loader.exec_module(R)


def _b(delta, lo, hi, eb=0.1):
    return {"error_a": eb - delta, "error_b": eb, "delta": delta, "ci95": [lo, hi]}


def test_target_must_improve_beyond_floor():
    boot = {"paws": _b(-0.05, -0.08, -0.02), "condaqa": _b(0.0, -0.01, 0.01), "order": _b(0, 0, 0, eb=0)}
    c = R.judge_gate1(boot, ["paws"], {"paws": 0.02})
    assert c["G1_target"]["status"] == "PASS" and c["G1_others"]["status"] == "PASS" and c["order"]["status"] == "PASS"
    c = R.judge_gate1(boot, ["paws"], {"paws": 0.06})
    assert c["G1_target"]["status"] == "FAIL"


def test_other_slice_regression_fails():
    boot = {"paws": _b(-0.05, -0.08, -0.02), "noise": _b(0.04, 0.01, 0.07), "order": _b(0, 0, 0, eb=0)}
    assert R.judge_gate1(boot, ["paws"], {})["G1_others"]["status"] == "FAIL"


def test_order_flip_fails():
    boot = {"paws": _b(-0.05, -0.08, -0.02), "order": _b(0.01, 0, 0.02, eb=0.01)}
    assert R.judge_gate1(boot, ["paws"], {})["order"]["status"] == "FAIL"


def test_bench_rss_and_latency():
    a = {"mem_after_all": {"VmHWM": 240}, "latency_all": {"p50_ms": 600, "p95_ms": 2200}}
    b = {"mem_after_all": {"VmHWM": 250}, "latency_all": {"p50_ms": 640, "p95_ms": 2300}}
    r = R.judge_bench(a, b, 260)
    assert r["rss"]["status"] == "PASS" and r["latency"]["status"] == "PASS"
    b["latency_all"]["p50_ms"] = 700
    assert R.judge_bench(a, b, None)["latency"]["status"] == "FAIL"
    b["mem_after_all"]["VmHWM"] = 430
    assert R.judge_bench(a, b, None)["rss"]["status"] == "FAIL"


def test_verdict_pending_is_not_pass():
    assert R.verdict({"x": {"status": "PASS"}, "y": {"status": "PENDING"}}) == "PENDING"
    assert R.verdict({"x": {"status": "FAIL"}, "y": {"status": "PENDING"}}) == "FAIL"


def test_jevbench_against_the_mean_of_seed_runs(tmp_path):
    import json
    def run(name, correct):
        d = tmp_path / name
        d.mkdir()
        (d / "results.jsonl").write_text("".join(json.dumps({"task_id": f"t{i}", "correct": c}) + "\n"
                                                 for i, c in enumerate(correct)))
        return d
    a1 = run("a1", [True] * 60 + [False] * 40)   # .60
    a2 = run("a2", [True] * 40 + [False] * 60)   # .40
    b = run("b", [True] * 50 + [False] * 50)     # .50
    r = R.judge_jev([a1, a2], b)
    assert abs(r["acc_a"] - 0.5) < 1e-9 and abs(r["delta"]) < 1e-9 and r["seeds_a"] == 2
    single = R.judge_jev(a1, b)
    assert abs(single["acc_a"] - 0.6) < 1e-9 and single["seeds_a"] == 1


def test_stability_criterion_fails_when_more_seeds_collapse():
    boot = {"paws": {"errors_a": [0.18, 0.2, 0.22, 0.21], "errors_b": [0.17, 0.46, 0.19, 0.47]},
            "injection": {"errors_a": [0.1, 0.11, 0.55, 0.12], "errors_b": [0.1, 0.1, 0.1, 0.1]}}
    c = R.judge_stability(boot)
    assert c["status"] == "FAIL" and c["slices"]["paws"]["rate_b"] == 0.5
    boot["paws"]["errors_b"] = [0.17, 0.19, 0.2, 0.21]
    assert R.judge_stability(boot)["status"] == "PASS"


def test_jevbench_anchor_is_paired_against_the_best_ever_run(tmp_path):
    import json

    def run(name, correct):
        d = tmp_path / name
        d.mkdir()
        (d / "results.jsonl").write_text("".join(json.dumps({"task_id": f"t{i}", "correct": c}) + "\n"
                                                 for i, c in enumerate(correct)))
        return d
    best = run("best", [True] * 60 + [False] * 40)
    same = run("same", [True] * 60 + [False] * 40)
    worse = run("worse", [True] * 45 + [False] * 55)  # loses 15 of the best-ever model's correct items
    assert R.judge_anchor([best], [same])["status"] == "PASS"  # parity passes (paired: no binomial width)
    assert R.judge_anchor([best], [worse])["status"] == "FAIL"


def test_stability_compares_collapse_counts_at_the_candidate_seed_count():
    # P3 (Fable 0.1-0.3): 1 collapse in 5 baseline seeds allows ceil(0.2 x 4) = 1 collapse in 4 candidate seeds
    boot = {"injection": {"errors_a": [0.105, 0.192, 0.553, 0.112, 0.117], "errors_b": [0.027, 0.138, 0.223, 0.807]}}
    c = R.judge_stability(boot)
    assert c["status"] == "PASS" and c["slices"]["injection"]["allowed_b"] == 1
    boot["injection"]["errors_b"] = [0.027, 0.5, 0.223, 0.807]  # 2 collapses: more than the baseline's share allows
    assert R.judge_stability(boot)["status"] == "FAIL"
    boot["injection"]["errors_a"] = [0.1, 0.11, 0.12, 0.1, 0.1]  # baseline never collapses: none allowed
    boot["injection"]["errors_b"] = [0.027, 0.1, 0.223, 0.807]
    assert R.judge_stability(boot)["status"] == "FAIL"


def test_anchor_bound_is_tighter_for_recipe_means(tmp_path):
    import json

    def run(name, correct):
        d = tmp_path / name
        d.mkdir()
        (d / "results.jsonl").write_text("".join(json.dumps({"task_id": f"t{i}", "correct": c}) + "\n"
                                                 for i, c in enumerate(correct)))
        return d
    best = run("best", [True] * 120 + [False] * 111)
    b1 = run("b1", [True] * 112 + [False] * 119)  # about -3.5 pt vs best-ever
    b2 = run("b2", [True] * 112 + [False] * 119)
    r = R.judge_anchor([best], [b1, b2])
    assert r["rule"].startswith("vs best-ever run (recipe mean)") and "-3.0" in r["rule"]
    assert r["status"] == "FAIL"  # Fable G17-4: -3.5 pt is past the drift bound
    p1, p2 = run("p1", [True] * 120 + [False] * 111), run("p2", [True] * 120 + [False] * 111)
    assert R.judge_anchor([best], [p1, p2])["status"] == "PASS"  # exact parity passes (it failed before)
    assert R.judge_anchor([best], [b1])["rule"].endswith("-6.5 pt")  # a single run keeps the G2 width
