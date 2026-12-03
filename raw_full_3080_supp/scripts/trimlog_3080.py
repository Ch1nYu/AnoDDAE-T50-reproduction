import json
from pathlib import Path
import numpy as np
from scipy.stats import wilcoxon, spearmanr
import sys

REPO = Path(__file__).resolve().parents[2]
ROOT = REPO / "raw_full_3080"
sys.path.insert(0, str(REPO))
from anoddae_repro.data import CLASSICAL, benchmark_datasets

EXPS = {"score": "impr_trim0.1_T50", "random": "impr_randtrim0.1_T50"}
groups = {g: {} for g in benchmark_datasets()}

for m, exp in EXPS.items():
    last = {}
    with open(ROOT / "results" / f"{exp}_gpu2.jsonl", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                r = json.loads(line)
                if "error" not in r:
                    last[(r["file"], r["seed"])] = r
    assert len(last) == 726, (exp, len(last))
    for k, r in last.items():
        z = np.load(ROOT / "results" / "trimlog" / exp / "dte2_cap50000" / "tag_gpu2" / "unsup" / f"{k[0]}_s{k[1]}.npz")
        y = z["y_train"].astype(float)
        d = z["dropped"]
        assert d.shape[0] == 9, k
        n_anom = y.sum()
        rec = y[d[-1]].sum() / n_anom if n_anom else np.nan
        ceil = min(1.0, d.shape[1] / n_anom) if n_anom else np.nan
        g = groups[k[0] if k[0] in CLASSICAL else k[0].split("_")[0]].setdefault(m, [])
        g.append(dict(base=float(y.mean()), drop=float(y[d].mean()), recall=float(rec), ceil=float(ceil), ap=float(r["metrics"]["official"]["ap"])))

rows = []
for g, v in sorted(groups.items()):
    row = {"dataset": g}
    for m in EXPS:
        for f in ("base", "drop", "recall", "ceil", "ap"):
            row[f"{m}_{f}"] = float(np.nanmean([x[f] for x in v[m]]))
    rows.append(row)

assert len(rows) == 57
col = lambda c: np.array([r[c] for r in rows])
base, sd, rd = col("score_base") * 100, col("score_drop") * 100, col("random_drop") * 100
lift = sd / np.where(base > 0, base, np.nan)
print(f"n_groups={len(rows)} (full 3080 dte2, 6 seeds, 726 jobs each)")
print(f"mean57 anomaly share %: training {base.mean():.2f}  scored-dropped {sd.mean():.2f}  random-dropped {rd.mean():.2f}")
print(f"scored drop > base in {int((sd > base).sum())}/57 groups, < base in {int((sd < base).sum())}; median lift {np.nanmedian(lift):.2f}x, mean lift {np.nanmean(lift):.2f}x")
print(f"Wilcoxon scored vs random dropped share: p={wilcoxon(sd, rd).pvalue:.3g}")
print(f"Wilcoxon scored dropped vs training share: p={wilcoxon(sd, base).pvalue:.3g}")
print(f"last-round recall of training anomalies: scored {np.nanmean(col('score_recall')):.3f} (ceiling {np.nanmean(col('score_ceil')):.3f}), random {np.nanmean(col('random_recall')):.3f}")
gain = col("score_ap") - col("random_ap")
rho = spearmanr(sd - rd, gain)
print(f"Spearman (scored - random dropped share) vs (scored - random AP): rho={rho.statistic:.3f} p={rho.pvalue:.3g}")
print("groups where scored drop < training share: " + ", ".join(r["dataset"] for r in rows if r["score_drop"] < r["score_base"]))

