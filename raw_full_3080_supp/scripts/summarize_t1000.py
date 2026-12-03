"""Summarise ddae_unsup_T1000_gpu2.jsonl (full, unsup, dte2, 5 seeds) the same way as SUMMARY.md mean57."""
import json, statistics as st, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent.parent
CV = ["CIFAR10", "FashionMNIST", "MNIST-C", "MVTec-AD", "SVHN"]
NLP = ["20news", "agnews", "amazon", "imdb", "yelp"]
PAPER_DDAE_UNSUP = (32.77, 74.08)  # analyze.py PAPER_TABLE1 (PR-AUC, ROC)

def group(f):
    h = f.split("_")[0]
    return h if h in CV + NLP else f

recs = {}
for line in open(HERE / "ddae_unsup_T1000_gpu2.jsonl", encoding="utf-8"):
    if line.strip():
        r = json.loads(line)
        if "error" not in r:
            recs[(r["file"], r["seed"])] = r
print("records", len(recs), "files", len({k[0] for k in recs}), "seeds", sorted({k[1] for k in recs}))

def mean57(seeds, key=lambda r: r["metrics"]["official"]["ap"]):
    g = {}
    for (f, s), r in recs.items():
        if s in seeds:
            g.setdefault(group(f), []).append(key(r))
    assert len(g) == 57, len(g)
    return float(np.mean([np.mean(v) for v in g.values()])), g

out = []
for name, seeds in (("5 seeds", {0, 1, 2, 3, 4}), ("seeds 0-2", {0, 1, 2})):
    ap, gap = mean57(seeds)
    roc, _ = mean57(seeds, lambda r: r["metrics"]["official"]["roc"])
    out.append(f"{name}: AP mean57 {ap:.2f}  ROC mean57 {roc:.2f}  (paper DDAE unsup {PAPER_DDAE_UNSUP[0]} / {PAPER_DDAE_UNSUP[1]}; diff AP {ap-PAPER_DDAE_UNSUP[0]:+.2f}, ROC {roc-PAPER_DDAE_UNSUP[1]:+.2f})")
    # per-seed mean57 spread
    per_seed = [mean57({s})[0] for s in sorted(seeds)]
    out.append(f"  per-seed AP mean57: " + ", ".join(f"{x:.2f}" for x in per_seed) + f"  (sd {np.std(per_seed, ddof=1):.2f})")
for v in ("paper", "stepnorm", "featnorm", "centroid"):
    ap, _ = mean57({0, 1, 2, 3, 4}, lambda r, v=v: r["metrics"][v]["ap"])
    roc, _ = mean57({0, 1, 2, 3, 4}, lambda r, v=v: r["metrics"][v]["roc"])
    out.append(f"  score variant {v:9s}: AP {ap:.2f} ROC {roc:.2f}")

rho = [r["official_cen_rho"] for r in recs.values() if r.get("official_cen_rho") is not None]
out.append(f"official_cen_rho (Spearman official score vs centroid score, per job, n={len(rho)}): median {st.median(rho):.3f} mean {st.mean(rho):.3f} min {min(rho):.3f}; share >=0.9: {np.mean(np.array(rho)>=0.9):.2f}")
rho57, _ = mean57({0, 1, 2, 3, 4}, lambda r: r["official_cen_rho"])
out.append(f"  official_cen_rho mean57: {rho57:.3f}")

# per_step: single-step AP and cumulative AP, mean57 by step index
ts = next(iter(recs.values()))["per_step"]["t"]
def ps(field, i):
    return mean57({0, 1, 2, 3, 4}, lambda r: r["per_step"][field][i])[0]
step_ap = [ps("step", i) for i in range(len(ts))]
cum_ap = [ps("cum", i) for i in range(len(ts))]
step_roc = [ps("step_roc", i) for i in range(len(ts))]
best = int(np.argmax(step_ap))
out.append(f"per_step: {len(ts)} logged steps t={ts[0]}..{ts[-1]} (evenly spaced, rounded linspace)")
for i in (0, 1, 2, 4, 9, 19, 29, 49, 74, 99):
    out.append(f"  t={ts[i]:4d}: single-step AP {step_ap[i]:.2f} ROC {step_roc[i]:.2f} | cumulative(1..t) AP {cum_ap[i]:.2f}")
out.append(f"  best single step t={ts[best]} AP {step_ap[best]:.2f}; last cumulative AP {cum_ap[-1]:.2f}")
csv = ["t,step_ap_mean57,step_roc_mean57,cum_ap_mean57"] + [f"{t},{a:.4f},{r:.4f},{c:.4f}" for t, a, r, c in zip(ts, step_ap, step_roc, cum_ap)]
(HERE / "ddae_unsup_T1000_per_step_mean57.csv").write_text("\n".join(csv) + "\n", encoding="utf-8")
# per-dataset table
_, g5 = mean57({0, 1, 2, 3, 4})
rows = ["dataset,ap_mean_5seeds"] + [f"{k},{np.mean(v):.4f}" for k, v in sorted(g5.items())]
(HERE / "ddae_unsup_T1000_datasets.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
txt = "\n".join(out)
(HERE / "ddae_unsup_T1000_summary.txt").write_text(txt + "\n", encoding="utf-8")
print(txt)
