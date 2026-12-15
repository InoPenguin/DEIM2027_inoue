"""Geometry of the task codes of the linear-state Senders over time (added 2026-11-16; no training).

    python -m tankyu.figs.lib.geometry --root <run JSONs> --models <root>[,<root>...] [--out results/geometry]
    python -m tankyu.figs.lib.geometry --root <run JSONs> --rerun results/toy_models      # see below

State of a linear-state Sender at step t for the task (a, b): h_t = A^t (W_1 e_a + W_2 e_b), t = 0 .. 2d - 1 (the steps
at which a symbol is read out). Per run and per t:
  cos    mean over all pairs (a < a') and (b < b') of |cos( A^t W_1 (e_a - e_a'), A^t W_2 (e_b - e_b') )|; 0 = the
         ingredient differences are orthogonal to the goal differences
  norm   mean norm of the ingredient differences, and of the goal differences
Runs: K = 2, n = 4, 5, d = 1-3, linear / non-expansive linear / orthogonal Senders, seeds 1-20 (the fig_rq2_delay runs),
succeeded (seen >= 0.9) runs only; also split into generalized (unseen >= 0.5) and not generalized (unseen < 0.5).
For two random directions in 64 dimensions the expected |cos| is 0.100 (RANDOM_COS).

Models: the original runs of the linear / non-expansive linear Senders did not save their models. --rerun re-runs the
succeeded ones with the same command and seed plus --save_models (which does not touch the random draws) and checks
every re-run against its original JSON (tankyu/figs/lib/verify.py compare). The orthogonal Senders' models are those saved
the same way on 2026-11-15 (tankyu2026 Graph/2026-11-15/repro).
Writes <out>/result.txt, data.json (all per-step and per-run values), fig_geometry_time.png / .pdf.
"""
import argparse
import json
import math
import os

import numpy as np
import torch

from tankyu.figs.lib.analysis import ARCH, CELL, COLOR, LABEL, JA, MARKER, load, load_sender, path
import tankyu.figs.lib.analysis as an

SENDERS = ("linear", "spec", "orth")
NS, DS, SEEDS = (4, 5), (1, 2, 3), range(1, 21)
RANDOM_COS = math.gamma(32) / (math.sqrt(math.pi) * math.gamma(32.5))  # E|cos| of two random directions, 64-d
lines = []


def out(s=""):
    print(s)
    lines.append(s)


def grid_of(sender, s):
    return "linctl_prereg" if s >= 11 else ("seq_count" if sender in ("gru", "orth") else "linctl_main")


def rerun(root, dest, workers):
    from tankyu.toy.grids import command, run_all
    from tankyu.figs.lib.verify import compare
    todo = []
    for sn in ("linear", "spec"):
        for n in NS:
            for d in DS:
                for s in SEEDS:
                    r = load(path(sn, n, d, s))
                    if r and r["seen"]["both"] >= 0.9:
                        todo.append((grid_of(sn, s), f"seq_{CELL[n]}_{ARCH[sn]}", d, s))
    jobs = []
    for t in todo:
        o, cmd = command(*t, dest)
        if not os.path.exists(o):
            jobs.append(cmd + ([] if "--save_models" in cmd else ["--save_models"]))
    run_all(jobs, workers)
    ok = 0
    for g, c, d, s in todo:
        rel = f"{g}/{c}/delay{d}_seed{s}.json"
        new = load(os.path.join(dest, rel))
        bad = ["MISSING"] if new is None else compare(load(os.path.join(root, rel)), new)
        ok += not bad
        print(("identical  " if not bad else "DIFFERENT  ") + rel + ("" if not bad else "  " + "; ".join(bad)))
    print(f"{ok} / {len(todo)} re-runs identical to the originals")


def geometry(snd, n, steps):
    """per step t = 0 .. steps - 1: mean |cos| over (ingredient pair, goal pair), mean norm of each kind of difference"""
    with torch.no_grad():
        W = snd.embed.weight.numpy().astype(np.float64)  # (hidden, 2 n)
        A = snd.A.weight.numpy().astype(np.float64)
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    D1 = np.stack([W[:, i] - W[:, j] for i, j in pairs], 1)
    D2 = np.stack([W[:, n + i] - W[:, n + j] for i, j in pairs], 1)
    cos, n1, n2 = [], [], []
    for _ in range(steps):
        a, b = np.linalg.norm(D1, axis=0), np.linalg.norm(D2, axis=0)
        cos.append(float(np.abs((D1 / a).T @ (D2 / b)).mean()))
        n1.append(float(a.mean()))
        n2.append(float(b.mean()))
        D1, D2 = A @ D1, A @ D2
    return dict(cos=cos, norm_ing=n1, norm_goal=n2)


def find_model(roots, rel):
    for r in roots:
        if os.path.exists(os.path.join(r, rel)):
            return os.path.join(r, rel)
    return None


def collect(model_roots):
    runs, missing = [], []
    for sn in SENDERS:
        for n in NS:
            for d in DS:
                for s in SEEDS:
                    p = path(sn, n, d, s)
                    r = load(p)
                    if r is None or r["seen"]["both"] < 0.9:
                        continue
                    pt = find_model(model_roots, os.path.relpath(p, an.R)[:-5] + ".pt")
                    if pt is None:
                        missing.append(p)
                        continue
                    g = geometry(load_sender(pt), n, 2 * d)
                    runs.append(dict(sender=sn, n=n, d=d, seed=s, seen=r["seen"]["both"], unseen=r["unseen"]["both"], **g))
    return runs, missing


def agg(rs, key):
    """mean and SD (ddof 1) over runs, per step"""
    x = np.array([r[key] for r in rs])
    return x.mean(0).tolist(), (x.std(0, ddof=1) if len(x) > 1 else np.zeros(x.shape[1])).tolist()


GROUPS = (("all", lambda r: True), ("generalized (unseen >= .5)", lambda r: r["unseen"] >= 0.5),
          ("not generalized (unseen < .5)", lambda r: r["unseen"] < 0.5))


def tables(runs):
    res = {}
    for gname, cond in GROUPS:
        out("\n" + "=" * 100)
        out(f"G. geometry over time, succeeded runs (seen >= .9), n = 4, 5 pooled: {gname}")
        out("   Sender | d | runs (n=4/5) | cos t=0 | cos last t | norm t=0 ingredient / goal | norm last t ingredient / goal"
            "   (mean ± SD over runs, ddof 1)")
        for sn in SENDERS:
            for d in DS:
                rs = [r for r in runs if r["sender"] == sn and r["d"] == d and cond(r)]
                if not rs:
                    out(f"  {JA[sn]:>6s} | d={d} | runs  0")
                    continue
                e = {"runs": len(rs), "by_n": {n: sum(r["n"] == n for r in rs) for n in NS}}
                for k in ("cos", "norm_ing", "norm_goal"):
                    e[k + "_mean"], e[k + "_sd"] = agg(rs, k)
                res[f"{gname}|{sn}|d{d}"] = e
                f = lambda k, t: f"{e[k + '_mean'][t]:.3f} ± {e[k + '_sd'][t]:.3f}" if len(rs) > 1 else f"{e[k + '_mean'][t]:.3f}（1試行）"
                out(f"  {JA[sn]:>6s} | d={d} | runs {len(rs):2d} ({e['by_n'][4]}/{e['by_n'][5]}) | {f('cos', 0)} | {f('cos', -1)} | "
                    f"{f('norm_ing', 0)} / {f('norm_goal', 0)} | {f('norm_ing', -1)} / {f('norm_goal', -1)}")
    out("\n" + "=" * 100)
    out("G2. per step (all succeeded runs): mean over runs of cos | norm ingredient | norm goal, t = 0 .. 2d - 1")
    for sn in SENDERS:
        for d in DS:
            e = res.get(f"all|{sn}|d{d}")
            if e:
                out(f"  {JA[sn]:>6s} d={d}: cos " + " ".join(f"{v:.3f}" for v in e["cos_mean"]) + " | ingredient "
                    + " ".join(f"{v:.3f}" for v in e["norm_ing_mean"]) + " | goal " + " ".join(f"{v:.3f}" for v in e["norm_goal_mean"]))
    out("\nG3. per n (all succeeded runs): cos t=0 -> last t")
    for sn in SENDERS:
        for d in DS:
            cells = []
            for n in NS:
                rs = [r for r in runs if r["sender"] == sn and r["d"] == d and r["n"] == n]
                if rs:
                    m, _ = agg(rs, "cos")
                    cells.append(f"n={n} {m[0]:.3f} -> {m[-1]:.3f} ({len(rs)})")
                    res[f"all|{sn}|d{d}|n{n}"] = {"runs": len(rs), "cos_mean": m}
            out(f"  {JA[sn]:>6s} d={d}: " + " | ".join(cells))
    return res


def figure(res, outdir):
    import matplotlib.pyplot as plt
    with plt.rc_context({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "xtick.labelsize": 9,
                         "ytick.labelsize": 9, "legend.fontsize": 9, "pdf.fonttype": 42, "ps.fonttype": 42}):
        w = 17 / 2.54
        fig, axes = plt.subplots(1, len(DS), figsize=(w, w * 0.34), sharey=True)
        top = max(m + sd for sn in SENDERS for d in DS if f"all|{sn}|d{d}" in res
                  for m, sd in zip(res[f"all|{sn}|d{d}"]["cos_mean"], res[f"all|{sn}|d{d}"]["cos_sd"]))
        top = math.ceil(top * 10) / 10
        for ax, d in zip(axes, DS):
            ts = np.arange(2 * d)
            ax.axhline(RANDOM_COS, color="#444444", ls=":", lw=1.0, zorder=1, label="Random directions")
            for sn in SENDERS:
                e = res.get(f"all|{sn}|d{d}")
                if not e:
                    continue
                m, sd = np.array(e["cos_mean"]), np.array(e["cos_sd"])
                ax.fill_between(ts, np.clip(m - sd, 0, None), m + sd, color=COLOR[sn], alpha=0.18, lw=0, zorder=2)
                ax.plot(ts, m, color=COLOR[sn], marker=MARKER[sn], ms=5, lw=1.6, label=LABEL[sn], zorder=3)
            ax.set_title(f"d = {d}")
            ax.set_xlabel("time step t")
            ax.set_xticks(ts)
            ax.set_xlim(-0.3, 2 * d - 0.7)
            ax.set_ylim(0, top)
            ax.grid(alpha=0.3)
        axes[0].set_ylabel("|cos| of ingredient and\ngoal differences")
        h, l = axes[0].get_legend_handles_labels()
        h, l = h[1:] + h[:1], l[1:] + l[:1]
        fig.tight_layout(rect=(0, 0.10, 1, 1))
        fig.legend(h, l, loc="lower center", ncol=len(h), frameon=False, bbox_to_anchor=(0.5, 0.0))
        for ext in ("png", "pdf"):
            fig.savefig(f"{outdir}/fig_geometry_time.{ext}", dpi=300, bbox_inches="tight", pad_inches=0.02)
        plt.close(fig)
    out(f"  -> {outdir}/fig_geometry_time.png / .pdf  (line = mean over runs, band = ± 1 SD over runs, dotted = "
        f"expected |cos| of random directions in 64-d, {RANDOM_COS:.4f})")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True, help="run JSONs (<root>/<grid>/<condition>/delay{d}_seed{s}.json)")
    p.add_argument("--models", default="", help="comma-separated roots of the saved models (.pt), searched in order")
    p.add_argument("--out", default="results/geometry")
    p.add_argument("--rerun", default="", help="re-run the succeeded linear / non-expansive runs with --save_models into this root")
    p.add_argument("--workers", type=int, default=64)
    a = p.parse_args()
    an.R = a.root.rstrip("/")
    if a.rerun:
        rerun(an.R, a.rerun, a.workers)
        return
    os.makedirs(a.out, exist_ok=True)
    runs, missing = collect([m for m in a.models.split(",") if m])
    out(f"runs with a model: {len(runs)}; succeeded runs WITHOUT a saved model: {len(missing)}")
    for m in missing:
        out("  no model: " + m)
    res = tables(runs)
    out()
    figure(res, a.out)
    json.dump({"random_cos": RANDOM_COS, "summary": res, "runs": runs}, open(f"{a.out}/data.json", "w"), indent=1)
    open(f"{a.out}/result.txt", "w").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
