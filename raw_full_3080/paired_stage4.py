"""Same-machine paired comparison for stage 4 (full unsup T50, protocol dte2, cap 50000, seeds 0-5).

Usage (from this folder):  python paired_stage4.py
Reads results/<exp>_gpu2.jsonl for the four methods below (all run on the lab RTX 3080:
randtrim/oracletrim by run_patch_4_5.cmd, original/trim by run_pair_stage4.cmd), averages
files and seeds within each of the 57 datasets (same rule as summarize.py / recompute.py) and writes
paired_stage4_datasets.csv, paired_stage4_mean57.csv and paired_stage4_stats.csv next to this script.

Statistics: two-sided Wilcoxon signed-rank over datasets via ../paired_stats.py, Holm-corrected
within each block; units=57 is the main analysis, units=56 merges 30_satellite and 31_satimage-2
(they share almost all rows), as in stats_tests.py / random_trim_control.py.
"""
import csv
import json
import math
import os
import sys
from statistics import mean

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from paired_stats import compare, fmt  # noqa: E402
from summarize import dataset_of  # noqa: E402

METHODS = {"original": "sweepT_50", "trim10": "impr_trim0.1_T50",
           "randtrim10": "impr_randtrim0.1_T50", "oracletrim10": "impr_oracletrim0.1_T50"}
PAIRS = [("trim10", "original"), ("randtrim10", "original"), ("oracletrim10", "original"),
         ("trim10", "randtrim10"), ("oracletrim10", "trim10")]
MERGE = {"30_satellite", "31_satimage-2"}
SAME_DATA = ("n_train", "n_test", "d", "anomaly_rate", "batch_size", "max_size")


def fail(msg):
    sys.exit(f"paired_stage4: {msg}")


runs = {}
for method, exp in METHODS.items():
    last = {}
    with open(os.path.join(HERE, "results", f"{exp}_gpu2.jsonl"), encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                r = json.loads(line)
                if "error" not in r:
                    last[(r["file"], r["seed"])] = r  # a retried job: the last success counts
    for (f, sd), r in last.items():
        if (r["exp"], r["setting"], r["protocol"], r.get("max_size")) != (exp, "unsup", "dte2", 50000):
            fail(f"{exp} {f} s{sd}: unexpected run settings")
        m = r["metrics"]["official"]
        if not all(math.isfinite(m[x]) and 0 <= m[x] <= 100 for x in ("ap", "roc")):
            fail(f"{exp} {f} s{sd}: metric outside 0-100")
    runs[method] = last

expected = set(runs["original"])
if len(expected) != 726 or {sd for _, sd in expected} != set(range(6)):
    fail(f"original: expected 121 files x 6 seeds, got {len(expected)} pairs")
for method, rs in runs.items():
    if set(rs) != expected:
        fail(f"{method}: file/seed set differs from original ({len(rs)} pairs)")
    for k, r in rs.items():
        if any(r[f] != runs["original"][k][f] for f in SAME_DATA):
            fail(f"{k}: data differs between original and {method}")

groups = {}
for method, rs in runs.items():
    for (f, _), r in rs.items():
        m = r["metrics"]["official"]
        groups.setdefault(dataset_of(f), {}).setdefault(method, []).append((m["ap"], m["roc"]))
if len(groups) != 57:
    fail(f"expected 57 datasets, got {len(groups)}")

metric_cols = [f"{m}_{k}" for m in METHODS for k in ("AP", "ROC_AUC")]
values = {ds: {f"{m}_{k}": mean(v[i] for v in g[m]) for m in METHODS for i, k in enumerate(("AP", "ROC_AUC"))}
          for ds, g in sorted(groups.items())}
units57 = list(values.values())
units56 = [v for ds, v in values.items() if ds not in MERGE]
units56.append({k: mean(values[ds][k] for ds in MERGE) for k in metric_cols})
results = compare(units57, PAIRS) + compare(units56, PAIRS)

outputs = {
    "paired_stage4_datasets.csv": [["dataset", *metric_cols]]
    + [[ds, *(f"{v[h]:.8f}" for h in metric_cols)] for ds, v in values.items()],
    "paired_stage4_mean57.csv": [["dataset", *metric_cols],
                                 ["mean57", *(f"{mean(v[h] for v in units57):.8f}" for h in metric_cols)]],
    "paired_stage4_stats.csv": [list(results[0])] + [list(fmt(r).values()) for r in results],
}
for name, table in outputs.items():
    with open(os.path.join(HERE, name), "w", newline="", encoding="utf-8") as fh:
        csv.writer(fh, lineterminator="\n").writerows(table)

print("mean57:", {h: round(mean(v[h] for v in units57), 2) for h in metric_cols})
for r in results:
    print(f"n={r['units']} {r['metric']:8} {r['comparison']:26} mean {r['mean_diff']:+7.2f}  "
          f"W/L {r['wins']:2}/{r['losses']:2}  p_holm={r['p_holm']:.3g}  r_rb={r['rank_biserial']:+.3f}")
