"""Summarize the AnoDDAE full 3080 run (lab, 2026-11-30) into SUMMARY.md.

Usage (from this folder):  python summarize.py
Reads results/*.jsonl copied from lab, writes SUMMARY.md next to this script.
Standard library only.

Rules
- A row is one (exp, file, setting, seed, protocol, max_size) job record.
- Records with an "error" key are counted as errors and excluded from means.
- Duplicate keys (a job appended twice) are counted; the last record wins, as in the runner.
- AP / ROC use metrics.official (percent).
- "mean57" (headline, same rule as recompute.py / tables/mean57.csv): average every
  (file, seed) record inside one of the 57 benchmark datasets (a CV/NLP family has several
  files), then average the 57 dataset means.
- "per-file": average seeds per file, then average files (lite runs use one file per family,
  so there per-file == mean57).
"""
import glob
import json
import os
from collections import defaultdict

CV_FAMILIES = ["CIFAR10", "FashionMNIST", "MNIST-C", "MVTec-AD", "SVHN"]
NLP_FAMILIES = ["20news", "agnews", "amazon", "imdb", "yelp"]
FAMILIES = set(CV_FAMILIES + NLP_FAMILIES)


def dataset_of(file):
    head = file.split("_")[0]
    return head if head in FAMILIES else file


HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")

# stage -> (title, list of (results file stem, exp name))
T5 = ["sweepT_5", "sweepT_20", "sweepT_50", "sweepT_100", "sweepT_300", "sweepT_1000",
      "sched_linear_T100", "sched_quadratic_T100", "sched_sigmoid_T100", "sched_exponential_T100",
      "sched_cosine-official_T100", "sched_cosine-fixed_T100"]
T6 = ["abl_temb0_T50", "abl_temb32_T50", "abl_cosfix_T50", "abl_ddaec0.1_T50", "abl_ddaec0.5_T50",
      "dae_s0.1", "dae_s0.5", "abl1k_base", "abl1k_temb0", "abl1k_temb32", "abl1k_cosfix",
      "abl1k_trim0.1", "abl1k_ddaec0.1", "abl1k_ddaec0.5"]
T7 = ["trimq0.0_T50", "trimq0.02_T50", "trimq0.05_T50", "trimq0.1_T50", "trimq0.15_T50",
      "trimq0.2_T50", "trimq0.3_T50", "trimq_oracle_T50", "trimq0.1_every5_T50", "trimq0.1_every20_T50"]
T8 = [(f"{e}_gpu2_clean{c}", e) for c in ("0", "0.05", "0.1", "0.2")
      for e in ("sweepT_50", "impr_trim0.1_T50", "impr_oracletrim0.1_T50")]

STAGES = [
    ("1", "Full semi Table 1: DDAE T50 (5 seeds, protocol dte)",
     [("ddae_semi_T50_gpu2", "ddae_semi_T50")], {"semi"}),
    ("2", "Full semi Table 1: DDAE-C T50 and DAE baselines (3 seeds, dte)",
     [("ddaec_semi_T50_gpu2", "ddaec_semi_T50"), ("dae_s0.1_gpu2", "dae_s0.1"),
      ("dae_s0.5_gpu2", "dae_s0.5")], {"semi"}),
    ("3", "Full unsup Table 1: DDAE-C T1000 and DAE baselines (3 seeds, dte2)",
     [("ddaec_unsup_T1000_gpu2", "ddaec_unsup_T1000"), ("dae_s0.1_gpu2", "dae_s0.1"),
      ("dae_s0.5_gpu2", "dae_s0.5")], {"unsup"}),
    ("4", "Full unsup T50 trimming controls (6 seeds, dte2; randtrim/oracletrim re-run offline by "
     "run_patch_4_5, original/trim added by run_pair_stage4; paired tests in paired_stage4.py)",
     [("sweepT_50_gpu2", "sweepT_50"), ("impr_trim0.1_T50_gpu2", "impr_trim0.1_T50"),
      ("impr_randtrim0.1_T50_gpu2", "impr_randtrim0.1_T50"),
      ("impr_oracletrim0.1_T50_gpu2", "impr_oracletrim0.1_T50")], {"unsup"}),
    ("5", "Lite T and schedule sweeps (3 seeds; re-run offline by run_patch_4_5)",
     [(f"{e}_gpu2_lite", e) for e in T5], {"semi", "unsup"}),
    ("6", "Lite ablations T50 and T1000 (3 seeds)",
     [(f"{e}_gpu2_lite", e) for e in T6], {"semi", "unsup"}),
    ("7", "Lite trim-quantile sweep (3 seeds)",
     [(f"{e}_gpu2_lite", e) for e in T7], {"semi", "unsup"}),
    ("8", "Lite clean-contamination sweep (unsup, 3 seeds, protocol cleanC)",
     T8, {"unsup"}),
]


def load(stem):
    path = os.path.join(RES, stem + ".jsonl")
    recs = []
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                recs.append(json.loads(line))
    return recs


def mean(xs):
    return sum(xs) / len(xs) if xs else float("nan")


def summarize(stem, exp, settings):
    recs = load(stem)
    if recs is None:
        return [dict(stem=stem, exp=exp, setting="-", missing=True)]
    groups = defaultdict(dict)  # (setting, protocol, max_size) -> key -> rec
    errors = defaultdict(int)
    dups = defaultdict(int)
    for r in recs:
        if r.get("exp") != exp or r.get("setting") not in settings:
            continue
        g = (r["setting"], r.get("protocol"), r.get("max_size"))
        if "error" in r:
            errors[g] += 1
            continue
        k = (r["file"], r["seed"])
        if k in groups[g]:
            dups[g] += 1
        groups[g][k] = r
    out = []
    for g in sorted(groups):
        rows = groups[g]
        per_file = defaultdict(lambda: ([], []))
        seeds = set()
        for (f, sd), r in rows.items():
            m = r["metrics"]["official"]
            per_file[f][0].append(m["ap"])
            per_file[f][1].append(m["roc"])
            seeds.add(sd)
        files = sorted(per_file)
        per_ds = defaultdict(lambda: ([], []))
        for f in files:
            per_ds[dataset_of(f)][0].extend(per_file[f][0])
            per_ds[dataset_of(f)][1].extend(per_file[f][1])
        dss = sorted(per_ds)
        out.append(dict(
            stem=stem, exp=exp, setting=g[0], protocol=g[1], max_size=g[2],
            rows=len(rows), files=len(files), datasets=len(dss), seeds=sorted(seeds),
            complete=len(rows) == len(files) * len(seeds),
            ap=mean([mean(per_ds[d][0]) for d in dss]),
            roc=mean([mean(per_ds[d][1]) for d in dss]),
            ap_file=mean([mean(per_file[f][0]) for f in files]),
            roc_file=mean([mean(per_file[f][1]) for f in files]),
            errors=errors[g], dups=dups[g], file_set=tuple(files)))
    return out


def fmt_table(rows):
    lines = ["| method / config | setting | protocol | cap | rows | datasets / files x seeds "
             "| AP mean57 | ROC mean57 | AP per-file | ROC per-file | err | dup |",
             "|---|---|---|---|---:|---|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        if r.get("missing"):
            lines.append(f"| {r['exp']} (`{r['stem']}.jsonl` MISSING) | - | - | - | 0 | - | - | - | - | - | - | - |")
            continue
        seeds = ",".join(str(s) for s in r["seeds"])
        mark = "" if r["complete"] else " (incomplete)"
        lines.append(f"| {r['exp']} | {r['setting']} | {r['protocol']} | {r['max_size']} | {r['rows']} | "
                     f"{r['datasets']} / {r['files']} x [{seeds}]{mark} | {r['ap']:.2f} | {r['roc']:.2f} | "
                     f"{r['ap_file']:.2f} | {r['roc_file']:.2f} | {r['errors']} | {r['dups']} |")
    return "\n".join(lines)


NOTES = r"""## Known facts and caveats

- Source: lab `C:\active\tmp\anoddae-full-2026-11-30` (repo commit 7b12a90), GPU RTX 3080,
  runner `run_full_3080.cmd` (stages 1-8, 2026-11-30) and `run_patch_4_5.cmd` (stages 4 and 5
  re-run offline with `uv run --offline` after a network drop around 15:00 broke them in the
  first pass; patch ran 20:09-21:26, all EXIT=0). The jsonl files for stages 4 and 5 hold only
  the patch records (no error or duplicate records, see `err` / `dup`).
- Stage 4 `sweepT_50` and `impr_trim0.1_T50` (the same-machine original and scored-trim rows) were
  added on 2026-12-01 16:34-17:03 by `run_pair_stage4.cmd` in the same lab folder (1452 jobs,
  0 failed, EXIT=0); their per-(file, seed) official AP equals the 2026-11-25 lab run in
  `../raw_gpu/` on all 726 pairs of each method.
- `sweepT_100` and `sched_linear_T100` are the same config (linear schedule, T=100), so their
  rows are identical. The automatic check at the end lists every pair of configs whose
  per-(file, seed) official AP and ROC are identical.
- Full stages (1-4) use protocol cap 50000 and all 121 files of the 57 datasets; lite stages
  (5-8) use cap 10000 and the first file per CV/NLP family (57 files = 57 datasets).
  Lite and full numbers are not directly comparable.
- semi = protocol `dte` (train on normals only); unsup = protocol `dte2` (contaminated train);
  stage 8 `cleanC` = unsup train with contamination rate C.
- `ddae_semi_T50_smoke3080.jsonl` is a pre-run smoke test (02:14) and is not part of any stage.
"""


def identical_pairs(stage_rows):
    """Configs whose official AP/ROC agree on every (file, seed) within one setting/protocol."""
    sig = defaultdict(list)
    for stem, exp, settings in stage_rows:
        recs = load(stem) or []
        by = defaultdict(dict)
        for r in recs:
            if "error" in r or r.get("exp") != exp or r.get("setting") not in settings:
                continue
            m = r["metrics"]["official"]
            by[(r["setting"], r.get("protocol"), r.get("max_size"))][(r["file"], r["seed"])] = (m["ap"], m["roc"])
        for g, d in by.items():
            sig[(g, tuple(sorted(d.items())))].append(exp)
    out = []
    for (g, _), exps in sig.items():
        exps = sorted(set(exps))
        if len(exps) > 1:
            out.append(f"- {g[0]} / {g[1]} / cap {g[2]}: " + " == ".join(f"`{e}`" for e in exps))
    return sorted(out)


def paired_stage4():
    """Render paired_stage4_*.csv (written by paired_stage4.py) if present."""
    import csv
    mpath, spath = (os.path.join(HERE, f"paired_stage4_{n}.csv") for n in ("mean57", "stats"))
    if not (os.path.exists(mpath) and os.path.exists(spath)):
        return []
    with open(mpath, newline="", encoding="utf-8") as fh:
        m = list(csv.DictReader(fh))[0]
    with open(spath, newline="", encoding="utf-8") as fh:
        stats = list(csv.DictReader(fh))
    names = [("original", "sweepT_50"), ("trim10", "impr_trim0.1_T50"),
             ("randtrim10", "impr_randtrim0.1_T50"), ("oracletrim10", "impr_oracletrim0.1_T50")]
    out = ["## Stage 4 paired comparison (same machine, 57 datasets)", "",
           "From `paired_stage4.py` (rerun it after new stage 4 results): two-sided Wilcoxon signed-rank "
           "over the 57 dataset means, Holm-corrected within each block (units x 5 comparisons x 2 metrics). "
           "units=56 merges 30_satellite and 31_satimage-2.", "",
           "| method | exp | AP mean57 | ROC mean57 |", "|---|---|---:|---:|"]
    out += [f"| {k} | {e} | {float(m[k + '_AP']):.2f} | {float(m[k + '_ROC_AUC']):.2f} |" for k, e in names]
    out += ["", "| units | metric | comparison | mean diff | median diff | W / L / T | p (Holm) | rank-biserial |",
            "|---:|---|---|---:|---:|---|---:|---:|"]
    out += [f"| {r['units']} | {r['metric']} | {r['comparison']} | {float(r['mean_diff']):+.2f} | "
            f"{float(r['median_diff']):+.2f} | {r['wins']} / {r['losses']} / {r['ties']} | "
            f"{float(r['p_holm']):.3g} | {float(r['rank_biserial']):+.3f} |" for r in stats]
    return out + [""]


def main():
    parts = ["# AnoDDAE full 3080 run (2026-11-30): summary", "",
             "Generated by `summarize.py` from `results/*.jsonl`; rerun `python summarize.py` to rebuild. "
             "Metric: `metrics.official` AP and ROC-AUC (percent). **mean57** = average of all (file, seed) "
             "records inside each of the 57 benchmark datasets, then average over datasets (same rule as "
             "`recompute.py` / `tables/mean57.csv`). **per-file** = seed mean per file, then mean over files. "
             "`err` = error records excluded; `dup` = repeated job keys (last kept).", "", NOTES]
    used = set()
    total_rows = 0
    all_members = []
    for sid, title, members, settings in STAGES:
        rows = []
        for stem, exp in members:
            used.add(stem)
            all_members.append((stem, exp, settings))
            rows += summarize(stem, exp, settings)
        rows.sort(key=lambda r: (r["setting"],))
        total_rows += sum(r.get("rows", 0) for r in rows)
        fsets = {r["file_set"] for r in rows if not r.get("missing")}
        parts += [f"## Stage {sid}: {title}", "", fmt_table(rows), ""]
        if len(fsets) > 1:
            parts += ["Note: methods in this stage were not run on the identical dataset-file set.", ""]
    others = sorted(os.path.basename(p)[:-6] for p in glob.glob(os.path.join(RES, "*.jsonl"))
                    if os.path.basename(p)[:-6] not in used)
    pairs = identical_pairs(all_members)
    parts += paired_stage4()
    parts += ["## Checks", "",
              f"- Total counted rows across stages: {total_rows} (the full `dae_s0.1_gpu2` / `dae_s0.5_gpu2` "
              "files are shared by stages 2 and 3, split by setting).",
              "- Result files not assigned to a stage: " + (", ".join(f"`{o}.jsonl`" for o in others) or "none"),
              "", "Configs with identical per-(file, seed) official AP and ROC (same model run twice):", ""]
    parts += pairs or ["- none"]
    parts += [""]
    dst = os.path.join(HERE, "SUMMARY.md")
    with open(dst, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(parts))
    print(f"wrote {dst}")


if __name__ == "__main__":
    main()
