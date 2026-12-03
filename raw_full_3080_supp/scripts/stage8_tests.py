"""Stage 8 (lite, unsup, cleanC) paired tests: Wilcoxon over 57 datasets, Holm over the 2 metrics
(official AP and ROC-AUC) of each (level, comparison)."""
import json
from pathlib import Path
import numpy as np
from scipy.stats import wilcoxon

RES = Path(__file__).resolve().parents[2] / "raw_full_3080" / "results"
OUT = Path(__file__).resolve().parents[1] / "stage8_tests.txt"

def load(exp, m="ap"):
    d = {}
    for line in open(RES / f"{exp}.jsonl", encoding="utf-8"):
        if line.strip():
            r = json.loads(line)
            if "error" not in r:
                d.setdefault(r["file"], {})[r["seed"]] = r["metrics"]["official"][m]
    assert len(d) == 57, (exp, len(d))
    return {f: np.mean(list(v.values())) for f, v in d.items()}

def holm(ps):
    order = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0.0
    for k, i in enumerate(order):
        run = max(run, min(1.0, (m - k) * ps[i])); adj[i] = run
    return adj

lines = []
for c in ("0", "0.05", "0.1", "0.2"):
    o = load(f"sweepT_50_gpu2_clean{c}")
    files = sorted(o)
    res = []
    for name, exp in (("trim10", "impr_trim0.1_T50"), ("oracletrim10", "impr_oracletrim0.1_T50")):
        x = load(f"{exp}_gpu2_clean{c}")
        diff = np.array([x[f] - o[f] for f in files])
        w = wilcoxon(diff)
        oR = load(f"sweepT_50_gpu2_clean{c}", "roc"); xR = load(f"{exp}_gpu2_clean{c}", "roc")
        pR = wilcoxon(np.array([xR[f] - oR[f] for f in files])).pvalue
        n = (diff != 0).sum()
        # rank-biserial from W+ / W-
        from scipy.stats import rankdata
        nz = diff[diff != 0]; rk = rankdata(np.abs(nz))
        rrb = (rk[nz > 0].sum() - rk[nz < 0].sum()) / rk.sum()
        res.append(dict(name=name, mo=np.mean(list(o.values())), mx=np.mean(list(x.values())), md=diff.mean(),
                        med=np.median(diff), W=(diff > 0).sum(), L=(diff < 0).sum(), T=(diff == 0).sum(), p=w.pvalue, pR=pR, rrb=rrb))
    adj = [holm(np.array([r["p"], r["pR"]]))[0] for r in res]
    for r, a in zip(res, adj):
        lines.append(f"clean{c:5s} {r['name']:13s} vs original: {r['mo']:.2f} -> {r['mx']:.2f} ({r['md']:+.2f} AP, median {r['med']:+.2f}) "
                     f"W/L/T {r['W']}/{r['L']}/{r['T']}  p_raw={r['p']:.3g}  p_holm(AP,ROC)={a:.3g}  p_roc_raw={r['pR']:.3g}  r_rb={r['rrb']:+.3f}")
txt = "\n".join(lines) + "\n"
OUT.write_text(txt, encoding="utf-8")
print(txt)
