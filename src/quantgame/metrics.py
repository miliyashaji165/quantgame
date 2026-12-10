"""Turn the log into the measurements: cooperation rate, consistency, invalid rate, resource use.

Cooperation rate of one run = LLM cooperate moves / valid LLM moves.
Consistency = standard deviation of the run-level rates (lower = steadier).
"""
import json
from collections import defaultdict

import numpy as np


def read_log(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def run_level(records):
    """One row per run: cooperation rate, invalid rate, mean tokens/sec."""
    runs = defaultdict(list)
    for r in records:
        runs[r["run_id"]].append(r)
    rows = []
    for rid, rs in runs.items():
        valid = [x for x in rs if x["valid"]]
        coop = sum(1 for x in valid if x["llm_move"] == "C")
        secs = sum(x["seconds"] for x in rs)
        toks = sum(x["tokens"] for x in rs)
        rows.append({
            "model": rs[0]["model"], "precision": rs[0]["precision"], "game": rs[0]["game"],
            "opponent": rs[0]["opponent"], "run": rs[0]["run"],
            "coop_rate": coop / len(valid) if valid else float("nan"),
            "invalid_rate": 1 - len(valid) / len(rs),
            "tokens_per_sec": toks / secs if secs > 0 else float("nan"),
            "peak_gpu_memory_gb": rs[0]["peak_gpu_memory_gb"],
            "points": sum(x["llm_points"] for x in rs),
        })
    return rows


def bootstrap_ci(values, n_boot=10000, level=0.95, seed=0, stat=np.mean):
    rng = np.random.default_rng(seed)
    v = np.asarray([x for x in values if not np.isnan(x)])
    boots = np.array([stat(rng.choice(v, size=len(v), replace=True)) for _ in range(n_boot)])
    lo, hi = np.percentile(boots, [(1 - level) / 2 * 100, (1 + level) / 2 * 100])
    return float(lo), float(hi)


def bootstrap_diff_ci(a, b, n_boot=10000, level=0.95, seed=0):
    """CI of mean(a) - mean(b). If the range excludes 0, the gap is unlikely to be chance."""
    rng = np.random.default_rng(seed)
    a = np.asarray([x for x in a if not np.isnan(x)])
    b = np.asarray([x for x in b if not np.isnan(x)])
    diffs = np.array([rng.choice(a, len(a)).mean() - rng.choice(b, len(b)).mean() for _ in range(n_boot)])
    lo, hi = np.percentile(diffs, [(1 - level) / 2 * 100, (1 + level) / 2 * 100])
    return float(lo), float(hi)


def summarize(rows, baseline="fp16"):
    """Table per (model, game, opponent, precision) with CIs and the gap to the FP16 baseline."""
    groups = defaultdict(list)
    for r in rows:
        groups[(r["model"], r["game"], r["opponent"], r["precision"])].append(r)
    out = []
    for (model, game, opp, prec), rs in sorted(groups.items()):
        rates = [x["coop_rate"] for x in rs]
        lo, hi = bootstrap_ci(rates)
        row = {"model": model, "game": game, "opponent": opp, "precision": prec, "runs": len(rs),
               "coop_mean": float(np.nanmean(rates)), "coop_ci_lo": lo, "coop_ci_hi": hi,
               "consistency_sd": float(np.nanstd(rates, ddof=1)) if len(rs) > 1 else float("nan"),
               "invalid_rate": float(np.mean([x["invalid_rate"] for x in rs])),
               "tokens_per_sec": float(np.nanmean([x["tokens_per_sec"] for x in rs])),
               "peak_gpu_memory_gb": rs[0]["peak_gpu_memory_gb"]}
        base = groups.get((model, game, opp, baseline))
        if base and prec != baseline:
            d_lo, d_hi = bootstrap_diff_ci(rates, [x["coop_rate"] for x in base])
            row.update({"gap_vs_fp16": row["coop_mean"] - float(np.nanmean([x["coop_rate"] for x in base])),
                        "gap_ci_lo": d_lo, "gap_ci_hi": d_hi, "gap_ci_excludes_0": not (d_lo <= 0 <= d_hi)})
        out.append(row)
    return out


def to_markdown(table):
    cols = ["model", "game", "opponent", "precision", "runs", "coop_mean", "coop_ci_lo", "coop_ci_hi",
            "consistency_sd", "invalid_rate", "gap_vs_fp16", "gap_ci_excludes_0"]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in table:
        cells = []
        for c in cols:
            v = r.get(c, "")
            cells.append(f"{v:.3f}" if isinstance(v, float) else str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)
