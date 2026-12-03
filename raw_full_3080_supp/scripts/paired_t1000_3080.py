"""Same-machine (RTX 3080, full, unsup, dte2) paired tests involving the new DDAE T=1000 run.
Per-dataset means over all files and seeds each run has; two-sided Wilcoxon over 57 datasets;
Holm over the listed comparisons x 2 metrics. Read-only on the repo."""
import json
from pathlib import Path
import numpy as np
from scipy.stats import wilcoxon

HERE = Path(__file__).resolve().parents[1]
RES = HERE.parent / "raw_full_3080" / "results"
CVNLP = {"CIFAR10", "FashionMNIST", "MNIST-C", "MVTec-AD", "SVHN", "20news", "agnews", "amazon", "imdb", "yelp"}
grp = lambda f: f.split("_")[0] if f.split("_")[0] in CVNLP else f

def load(path, variant="official"):
    last = {}
    for line in open(path, encoding="utf-8"):
        if line.strip():
            r = json.loads(line)
            if "error" not in r:
                last[(r["file"], r["seed"])] = r
    out = {}
    for m in ("ap", "roc"):
        g = {}
        for (f, s), r in last.items():
            g.setdefault(grp(f), []).append(r["metrics"][variant][m])
        assert len(g) == 57
        out[m] = {k: float(np.mean(v)) for k, v in g.items()}
    return out

T1K = load(HERE / "ddae_unsup_T1000_gpu2.jsonl")
CEN = load(HERE / "ddae_unsup_T1000_gpu2.jsonl", "centroid")
ORIG = load(RES / "sweepT_50_gpu2.jsonl")
TRIM = load(RES / "impr_trim0.1_T50_gpu2.jsonl")
DDAEC = load(RES / "ddaec_unsup_T1000_gpu2.jsonl")
comps = [("T1000 DDAE vs T50 original", T1K, ORIG), ("T50 trim10 vs T1000 DDAE", TRIM, T1K),
         ("T1000 DDAE-C(a=0.5) vs T1000 DDAE", DDAEC, T1K), ("T1000 official vs T1000 centroid score", T1K, CEN)]
rows = []
for name, a, b in comps:
    for m in ("ap", "roc"):
        ks = sorted(a[m]); d = np.array([a[m][k] - b[m][k] for k in ks])
        rows.append(dict(name=name, m=m, ma=np.mean([a[m][k] for k in ks]), mb=np.mean([b[m][k] for k in ks]),
                         md=d.mean(), med=np.median(d), W=int((d > 0).sum()), L=int((d < 0).sum()), p=wilcoxon(d).pvalue))
ps = np.array([r["p"] for r in rows]); order = np.argsort(ps); run = 0.0
for k, i in enumerate(order):
    run = max(run, min(1.0, (len(ps) - k) * ps[i])); rows[i]["ph"] = run
lines = [f"{r['name']:40s} {r['m'].upper():3s} {r['ma']:.2f} vs {r['mb']:.2f}  diff {r['md']:+.2f} (median {r['med']:+.2f})  W/L {r['W']}/{r['L']}  p_raw={r['p']:.3g}  p_holm={r['ph']:.3g}" for r in rows]
lines.append("Holm family: all 8 rows above (4 comparisons x 2 metrics). T1000 DDAE: 5 seeds; T50 runs: 6 seeds; DDAE-C T1000: 3 seeds.")
txt = "\n".join(lines) + "\n"
(HERE / "paired_t1000_3080.txt").write_text(txt, encoding="utf-8")
print(txt)
