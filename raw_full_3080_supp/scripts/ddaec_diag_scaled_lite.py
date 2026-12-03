"""Dimension-scaled lite DDAE-C diagnostic on lab RTX 3080 (semi T=50, dte, cap=10000, 57 lite files x 3 seeds).

Scans alpha in (0.01, 0.1, 0.5) and logs loss_rec, l_cont, d_pos, d_neg,
and latent z0 per-dim std to test whether large alpha collapses normal representations.
"""
from __future__ import annotations
import argparse, json, sys, time, traceback
from multiprocessing import get_context
from pathlib import Path
from statistics import mean
import numpy as np

REPO = Path(__file__).resolve().parents[2]
OUT_DIR = Path(__file__).resolve().parents[1]
OUT_JSONL = OUT_DIR / "ddaec_diag_scaled_lite.jsonl"
OUT_SUMMARY = OUT_DIR / "ddaec_diag_scaled_summary.txt"

ALPHAS = (0.01, 0.1, 0.5)
SEEDS = (0, 1, 2)


def run_one(job):
    alpha, file, seed = job
    import torch
    torch.set_num_threads(1)
    sys.path.insert(0, str(REPO))
    from anoddae_repro.data import make_split, batch_size_rule
    from anoddae_repro.models import DDAE, DEVICE
    from anoddae_repro.runner import _metrics

    t0 = time.time()
    try:
        split = make_split(file, "semi", seed, protocol="dte", max_size=10000)
        np.random.seed(seed)
        torch.manual_seed(seed)
        bs = batch_size_rule(split.n_total)
        model = DDAE(
            split.x_train.shape[1],
            hidden=(512, 512), act="lrelu", T=50, schedule="linear",
            beta_start=1e-4, beta_end=0.02, t_dim=4, epochs=100,
            batch_size=bs, lr=1e-3, contrastive_alpha=alpha, seed=seed,
        )
        # Custom fit identical to DDAE.fit, recording final-epoch diagnostics
        x_all = torch.as_tensor(split.x_train, dtype=torch.float32).to(DEVICE)
        opt = torch.optim.Adam(model.net.parameters(), lr=model.lr)
        n = len(x_all)
        last_stats = {}
        for ep in range(model.epochs):
            model.net.train()
            perm = torch.randperm(n)
            rec_s = cont_s = dp_s = dn_s = zstd_s = 0.0
            nb = 0
            for i in range(0, n, model.bs):
                x0 = x_all[perm[i:i + model.bs].to(DEVICE)]
                b = len(x0)
                t = torch.randint(1, model.T, (b,)).to(DEVICE)
                xt = model._corrupt(x0, t)
                x0_hat, zt = model.net(xt, t)
                loss_rec = ((x0_hat - x0) ** 2).mean()
                # RMS distance; vector_norm supplies a zero subgradient at coincident pairs.
                z0 = model.net.encode(x0, t)
                z0p = model.net.encode(x0[torch.randperm(b).to(DEVICE)], t)
                scale = z0.shape[1] ** 0.5
                d_pos = (z0 - z0p).norm(dim=1) / scale
                d_neg = (z0 - zt).norm(dim=1) / scale
                m = 1.0 + t.float() / model.T
                l_cont = torch.cat([d_pos ** 2, torch.relu(m - d_neg) ** 2]).mean()
                loss = (1 - alpha) * loss_rec + alpha * l_cont
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                if ep == model.epochs - 1:
                    with torch.no_grad():
                        rec_s += float(loss_rec.item())
                        cont_s += float(l_cont.item())
                        dp_s += float(d_pos.mean().item())
                        dn_s += float(d_neg.mean().item())
                        zstd_s += float(z0.std(dim=0, unbiased=False).mean().item()) if b > 1 else 0.0
                        nb += 1
            if ep == model.epochs - 1 and nb > 0:
                last_stats = dict(
                    loss_rec=rec_s / nb,
                    l_cont=cont_s / nb,
                    d_pos=dp_s / nb,
                    d_neg=dn_s / nb,
                    z0_std=zstd_s / nb,
                )

        sc = model.score(split.x_test)
        m_off = _metrics(split.y_test, sc["official"])
        return dict(
            alpha=alpha, file=file, seed=seed,
            ap=m_off["ap"], roc=m_off["roc"],
            wall=time.time() - t0, **last_stats,
        )
    except Exception:
        return dict(alpha=alpha, file=file, seed=seed, error=traceback.format_exc())
    finally:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--smoke', action='store_true', help='Run one dataset, seed, and alpha without writing results.')
    args = parser.parse_args()
    sys.path.insert(0, str(REPO))
    from anoddae_repro.data import benchmark_datasets, family_members
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    files = [family_members(dn)[0] for dn in benchmark_datasets()]
    assert len(files) == 57, len(files)
    if args.smoke:
        from anoddae_repro.models import DEVICE

        assert str(DEVICE).startswith('cuda'), DEVICE
        record = run_one((ALPHAS[0], files[0], SEEDS[0]))
        if 'error' in record:
            raise RuntimeError(record['error'])
        print(json.dumps(record, allow_nan=False), flush=True)
        return

    done = set()
    if OUT_JSONL.exists():
        for line in open(OUT_JSONL, encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                if "error" not in r:
                    done.add((r["alpha"], r["file"], r["seed"]))

    jobs = [(a, f, s) for a in ALPHAS for f in files for s in SEEDS if (a, f, s) not in done]
    print(f"Total jobs to run: {len(jobs)} (already done: {len(done)})", flush=True)
    t_all = time.time()
    ok = fail = 0
    if jobs:
        with get_context("spawn").Pool(processes=5) as pool, open(OUT_JSONL, "a", encoding="utf-8") as fh:
            for rec in pool.imap_unordered(run_one, jobs):
                fh.write(json.dumps(rec) + "\n")
                fh.flush()
                if "error" in rec:
                    fail += 1
                    print("FAIL:", rec["alpha"], rec["file"], rec["seed"], rec["error"][:200], flush=True)
                else:
                    ok += 1
                    if ok % 100 == 0:
                        print(f"  progress: {ok}/{len(jobs)} ({time.time()-t_all:.1f}s)", flush=True)
    print(f"Finished: ok={ok}, fail={fail}, elapsed={time.time()-t_all:.1f}s", flush=True)

    # Summarize
    recs = {}
    for line in open(OUT_JSONL, encoding="utf-8"):
        if line.strip():
            r = json.loads(line)
            if "error" not in r:
                recs[(r["alpha"], r["file"], r["seed"])] = r
    lines = ["alpha | n_jobs | AP_mean57 | ROC_mean57 | loss_rec | l_cont | d_pos | d_neg | z0_std"]
    lines.append("---|---|---|---|---|---|---|---|---")
    for a in ALPHAS:
        sub = [r for (al, _, _), r in recs.items() if al == a]
        if not sub:
            continue
        by_f = {}
        for r in sub:
            by_f.setdefault(r["file"], []).append(r)
        agg = lambda k: mean(mean(x[k] for x in v) for v in by_f.values())
        lines.append(
            f"{a} | {len(sub)} | {agg('ap'):.2f} | {agg('roc'):.2f} | "
            f"{agg('loss_rec'):.4f} | {agg('l_cont'):.4f} | {agg('d_pos'):.4f} | {agg('d_neg'):.4f} | {agg('z0_std'):.4f}"
        )
    text = "\n".join(lines) + "\n"
    OUT_SUMMARY.write_text(text, encoding="utf-8")
    print("\n" + text, flush=True)
    if len(recs) != len(ALPHAS) * len(files) * len(SEEDS):
        raise SystemExit('Incomplete diagnostic. Retry to run the missing jobs.')


if __name__ == "__main__":
    main()

