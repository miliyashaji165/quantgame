import numpy as np
from quantgame.metrics import bootstrap_ci, bootstrap_diff_ci, run_level, summarize
from quantgame.runner import run_experiment
from quantgame.metrics import read_log


def test_bootstrap_ci_contains_mean():
    v = [0.5, 0.6, 0.4, 0.55, 0.45, 0.5, 0.52, 0.48]
    lo, hi = bootstrap_ci(v)
    assert lo < np.mean(v) < hi


def test_diff_ci_excludes_zero_for_clear_gap():
    lo, hi = bootstrap_diff_ci([0.9, 0.92, 0.88, 0.91, 0.9], [0.5, 0.52, 0.48, 0.51, 0.5])
    assert lo > 0


def test_diff_ci_includes_zero_for_same_data():
    a = [0.5, 0.6, 0.4, 0.55, 0.45]
    lo, hi = bootstrap_diff_ci(a, a)
    assert lo <= 0 <= hi


def test_cooperation_rate_and_summary(tmp_path):
    cfg = {"experiment": "t", "seed": 1, "rounds": 10, "runs": 30,
           "models": [{"name": "mock", "precisions": ["fp16", "int4"]}],
           "games": ["prisoners_dilemma"], "opponents": ["always_cooperate"],
           "decoding": {"do_sample": False}, "output_dir": str(tmp_path)}
    rows = run_level(read_log(run_experiment(cfg, log=lambda *_: None)))
    assert len(rows) == 60 and all(0 <= r["coop_rate"] <= 1 for r in rows)
    table = {r["precision"]: r for r in summarize(rows)}
    assert "gap_vs_fp16" in table["int4"] and "gap_vs_fp16" not in table["fp16"]
    assert table["int4"]["coop_mean"] < table["fp16"]["coop_mean"]   # the mock is built to cooperate less at int4
