"""Same-machine (RTX 3080, full, unsup, dte2, T=1000, 5 seeds) trim controls.
Two-sided Wilcoxon over 57 dataset means; Holm over 3 comparisons x 2 metrics (as paired_stage4.py)."""
import json
from pathlib import Path
import numpy as np
from scipy.stats import wilcoxon

HERE = Path(__file__).resolve().parents[1]
CVNLP = {"CIFAR10", "FashionMNIST", "MNIST-C", "MVTec-AD", "SVHN", "20news", "agnews", "amazon", "imdb", "yelp"}
grp = lambda f: f.split("_")[0] if f.split("_")[0] in CVNLP else f

def load(name):
    last = {}
    for line in open(HERE / name, encoding="utf-8"):
        if line.strip():
            r = json.loads(line)
            if "error" not in r:
                last[(r["file"], r["seed"])] = r
    assert len(last) == 605, (name, len(last))
    out = {}
    for m in ("ap", "roc"):
        g = {}
        for (f, s), r in last.items():
            g.setdefault(grp(f), []).append(r["metrics"]["official"][m])
        out[m] = {k: float(np.mean(v)) for k, v in g.items()}
    return out

base, trim, rand = (load(n) for n in ("ddae_unsup_T1000_gpu2.jsonl", "impr_trim0.1_T1000_gpu2.jsonl", "impr_randtrim0.1_T1000_gpu2.jsonl"))
rows = []
for name, a, b in (("trim10 vs original", trim, base), ("randtrim10 vs original", rand, base), ("trim10 vs randtrim10", trim, rand)):
    for m in ("ap", "roc"):
        ks = sorted(a[m]); d = np.array([a[m][k] - b[m][k] for k in ks])
        rows.append(dict(name=name, m=m, ma=np.mean([a[m][k] for k in ks]), mb=np.mean([b[m][k] for k in ks]), md=d.mean(),
                         med=np.median(d), W=int((d > 0).sum()), L=int((d < 0).sum()), p=wilcoxon(d).pvalue))
ps = np.array([r["p"] for r in rows]); run = 0.0
for k, i in enumerate(np.argsort(ps)):
    run = max(run, min(1.0, (len(ps) - k) * ps[i])); rows[i]["ph"] = run
lines = [f"{r['name']:24s} {r['m'].upper():3s} {r['ma']:.2f} vs {r['mb']:.2f}  diff {r['md']:+.2f} (median {r['med']:+.2f})  W/L {r['W']}/{r['L']}  p_raw={r['p']:.3g}  p_holm={r['ph']:.3g}" for r in rows]
txt = "\n".join(lines) + "\nHolm family: 6 rows (3 comparisons x 2 metrics). All runs: RTX 3080, full, dte2, T=1000, seeds 0-4.\n"
(HERE / "paired_t1000_trim_3080.txt").write_text(txt, encoding="utf-8")
print(txt)
