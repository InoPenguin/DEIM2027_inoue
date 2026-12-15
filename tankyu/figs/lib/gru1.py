"""Input-once GRU Sender on every toy condition the paper runs the GRU Sender in (2026-11-17; no training).

    python -m tankyu.figs.lib.gru1 --root <original run JSONs> [--gru1 results/toy] [--out results/gru1_all]

The four Senders' runs are read from --root exactly as tankyu/figs/lib/analysis.py reads them; the input-once GRU's from
--gru1 (grids gru1_s1_20, gru1_seq_s1_20, gru1_seq_d48, gru1_opt_sgd, gru1_rq3 of tankyu/toy/grids.py). Output:
  J1  d = 1 (table 2): n | Sender | seen | unseen (mean ± SD, ddof 1, seeds 1-20) | successes .9
  J2  optimizers (table 4): n | Sender | Adam / SGD | successes .9 | unseen of succeeded (seeds 1-10)
  J3  table 5's aggregation (12 cells n x d, d = 1-3) for seeds 11-20 (= linctl_prereg, the table's runs) and 1-10
  J4  structure (table 3): d = 1, n pooled, seeds 1-20, succeeded runs
  J5  every plotted cell: GRU vs input-once GRU vs linear (K = 2 d = 1-3, RQ3, phase diagram)
  figures fig_rq2_delay_nodots_gru1, fig_rq3_attributes_nodots_s20_k2-4_gru1, f14_levels_compact_nonote_gru1
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

import tankyu.figs.lib.analysis as an
from tankyu.figs.lib.analysis import (BSTYLE, CELL, COND3, DS, KS, LVCOL, METRICS, NS, draw_boundaries, kn3, k2, level, load,
                                 maj, ms, out, stats)

G1 = "results/toy"
NAME = dict(an.JA, gru1="入力1回GRU")
_path, _path3 = an.path, an.path3


def path(sender, n, d, s, grid=None):
    if sender != "gru1":
        return _path(sender, n, d, s, grid)
    if grid == "opt_main_sgd":
        g = "gru1_opt_sgd"
    elif d >= 4:
        g = "gru1_seq_d48"
    else:
        g = "gru1_s1_20" if n in (4, 5) else "gru1_seq_s1_20"
    return f"{G1}/{g}/seq_{CELL[n]}_gru1/delay{d}_seed{s}.json"


def path3(sender, K, d, s):
    if sender != "gru1":
        return _path3(sender, K, d, s)
    return f"{G1}/gru1_rq3/{COND3[K]}_gru1/delay{d}_seed{s}.json" if K <= 4 and d <= 3 else None


def runs(sender, n, d, seeds, grid=None):
    rs = [load(path(sender, n, d, s, grid)) for s in seeds]
    miss = [s for s, r in zip(seeds, rs) if r is None]
    return [r for r in rs if r], miss


def seen_unseen(rs):
    return [r["seen"]["both"] for r in rs], [r["unseen"]["both"] for r in rs]


def j1():
    out("=" * 100)
    out("J1. d = 1 (table 2): K = 2, seeds 1-20; seen / unseen mean ± SD (ddof 1) over all runs")
    out("n | Sender | seen | unseen | successes .9 | runs")
    res = {}
    for n in NS:
        for sn in ("gru", "gru1"):
            rs, miss = runs(sn, n, 1, range(1, 21))
            se, un = seen_unseen(rs)
            res[f"n{n}_{sn}"] = dict(seen=se, unseen=un, s9=int(sum(x >= .9 for x in se)), missing=miss)
            out(f"{n} | {NAME[sn]} | {ms(se)} | {ms(un)} | {res[f'n{n}_{sn}']['s9']} | {len(rs)}"
                + (f"  MISSING seeds {miss}" if miss else ""))
    return res


def j2():
    out("\n" + "=" * 100)
    out("J2. optimizers (table 4): K = 2, d = 1, seeds 1-10; Adam lr 1e-3 / SGD lr 1")
    out("n | Sender | optimizer | successes .9 | unseen of succeeded (mean ± SD) | unseen all (mean)")
    res = {}
    for n in NS:
        for sn in ("gru", "gru1"):
            for lab, g in (("Adam", "seq_count"), ("SGD", "opt_main_sgd")):
                rs, miss = runs(sn, n, 1, range(1, 11), g)
                se, un = seen_unseen(rs)
                u9 = [u for s, u in zip(se, un) if s >= .9]
                res[f"n{n}|{sn}|{lab}"] = dict(s9=len(u9), unseen_s9=u9, unseen=float(np.mean(un)), runs=len(rs))
                out(f"{n} | {NAME[sn]} | {lab} | {len(u9)}/{len(rs)} | {ms(u9)} | {np.mean(un):.3f}"
                    + (f"  MISSING seeds {miss}" if miss else ""))
    return res


def j3():
    out("\n" + "=" * 100)
    out("J3. table 5's aggregation: K = 2, n in {3,4,5,7} x d (12 cells n x d for d = 1-3), 10 seeds per cell")
    out("    Sender | d | successes .9 / runs | unseen all (mean ± SD) | unseen of succeeded (mean ± SD)")
    res = {}
    for lab, seeds in (("seeds 11-20 (linctl_prereg, the runs of table 5)", range(11, 21)), ("seeds 1-10", range(1, 11))):
        out(f"  {lab}")
        for sn in ("gru", "gru1", "linear", "spec", "orth"):
            for d in (1, 2, 3, "all"):
                ds = (1, 2, 3) if d == "all" else (d,)
                rs = []
                for n in NS:
                    for dd in ds:
                        rs += runs(sn, n, dd, seeds)[0]
                se, un = seen_unseen(rs)
                u9 = [u for s, u in zip(se, un) if s >= .9]
                res[f"{lab[:11]}|{sn}|{d}"] = dict(runs=len(rs), s9=len(u9), unseen=un, unseen_s9=u9)
                out(f"    {NAME[sn]:>6s} | d={d} | {len(u9)}/{len(rs)} | {ms(un)} | {ms(u9)}")
    return res


def j4():
    out("\n" + "=" * 100)
    out("J4. structure (table 3): K = 2, d = 1, n in {3,4,5,7} pooled, seeds 1-20, succeeded runs (seen >= .9)")
    res = {}
    for sn in ("gru", "gru1", "linear", "spec", "orth"):
        ok = [(n, r) for n in NS for r in runs(sn, n, 1, range(1, 21))[0] if r["seen"]["both"] >= .9]
        res[sn] = {"runs": len(ok), "by_n": {n: sum(x[0] == n for x in ok) for n in NS}}
        for name, f in METRICS:
            res[sn][name] = [f(r) for _, r in ok]
        out(f"  {NAME[sn]:>6s}: runs {len(ok)} (per n {res[sn]['by_n']}) | "
            + " | ".join(f"{name} {ms(res[sn][name])}" for name, _ in METRICS))
    return res


def figures_and_j5():
    out("\n" + "=" * 100)
    out("J5. every plotted cell; cell = mean unseen (seen >= .9 / seen >= .5 / runs)")
    an.LABEL["gru1"] = "GRU (input once)"
    an.COLOR["gru1"] = "#7a7a7a"
    an.LINESTYLE["gru1"] = (0, (3, 2))
    an.MARKER["gru1"] = "v"
    order = ("gru", "gru1", "linear", "spec", "orth")
    pooled = {n: {sn: {d: stats([k2(sn, n, d, s) for s in range(1, 21)]) for d in (1, 2, 3)} for sn in order} for n in NS}
    out(" fig_rq2_delay: K = 2, seeds 1-20")
    for n in NS:
        for d in (1, 2, 3):
            out(f"   n={n} d={d} | " + " | ".join(f"{NAME[s]} {an.fmt(pooled[n][s][d])}" for s in order))
    an.paper_fig([1, 2, 3], NS, lambda n, sn, d: pooled[n][sn][d], order, "delay d", [f"n = {n}" for n in NS],
                 "fig_rq2_delay_nodots_gru1", dots=False)
    rq3 = ("gru", "gru1", "linear", "orth")
    Ks = [2, 3, 4]
    t20 = {d: {sn: {K: stats([kn3(sn, K, d, s) for s in range(1, 21)]) for K in Ks} for sn in rq3} for d in (1, 2, 3)}
    out(" fig_rq3_attributes_s20_k2-4: n = 3, held-out sum = 0, seeds 1-20")
    for d in (1, 2, 3):
        for K in Ks:
            out(f"   d={d} K={K} | " + " | ".join(f"{NAME[s]} {an.fmt(t20[d][s][K])}" for s in rq3))
    an.paper_fig(Ks, (1, 2, 3), lambda d, sn, K: t20[d][sn][K], rq3, "number of attributes K",
                 [f"d = {d}" for d in (1, 2, 3)], "fig_rq3_attributes_nodots_s20_k2-4_gru1", dots=False)
    grid = phase3()
    return {"rq2_delay": pooled, "rq3_attributes_s20_k2_4": t20, "phase": grid}


def phase3():
    out(" f14 phase diagram, seeds 1-10: rows n, columns d = 1..8, 'seen/unseen L'")
    grid = {}
    for sn in ("gru", "gru1", "orth"):
        for n in KS:
            for d in DS:
                rs = [load(path(sn, n, d, s, "seq_count")) for s in range(1, 11)]
                if not all(rs):
                    grid[(sn, n, d)] = None
                    continue
                se, un = seen_unseen(rs)
                grid[(sn, n, d)] = (float(np.mean(se)), float(np.mean(un)), maj([level(a, b, n) for a, b in zip(se, un)]))
        out(f"  {NAME[sn]}")
        for n in KS:
            out(f"    n={n}: " + "  ".join("  ---  " if grid[(sn, n, d)] is None else
                                          f"{grid[(sn, n, d)][0]:.2f}/{grid[(sn, n, d)][1]:.2f} L{grid[(sn, n, d)][2]}"
                                          for d in DS))
    if any(v is None for v in grid.values()):
        out("  f14_levels_compact_nonote_gru1 NOT drawn: runs missing")
        return {}
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 9, "pdf.fonttype": 42, "ps.fonttype": 42}):
        w = 17 / 2.54
        fig, axes = plt.subplots(1, 3, figsize=(w, w * 0.40), sharey=True)
        for ax, (sn, name) in zip(axes, (("gru", "GRU Sender"), ("gru1", "GRU Sender (input once)"),
                                         ("orth", "Orthogonal Sender"))):
            L = np.array([[grid[(sn, n, d)][2] for d in DS] for n in KS])
            ax.imshow(L, cmap=LVCOL, vmin=.5, vmax=4.5, origin="lower", aspect="auto")
            for i, n in enumerate(KS):
                for j, d in enumerate(DS):
                    se, un, _ = grid[(sn, n, d)]
                    ax.text(j, i, f"{se:.2f}\n{un:.2f}".replace("0.", "."), ha="center", va="center", fontsize=6.5,
                            linespacing=1.0, color="white" if L[i, j] == 4 else "#222222")
            draw_boundaries(ax, L)
            ax.set_xticks(range(len(DS)), DS)
            ax.set_yticks(range(len(KS)), KS)
            ax.set_xlabel("delay d")
            ax.set_title(name, fontsize=9, fontweight="bold")
        axes[0].set_ylabel("recipe types n")
        handles = [plt.Rectangle((0, 0), 1, 1, color=LVCOL(X - 1), label=lab) for X, lab in
                   ((1, "L1  seen < 1/C"), (2, "L2  seen = 1/C"), (3, "L3  seen > 1/C"), (4, "L4  L3 + unseen ≥ .5"))]
        handles += [Line2D([], [], color="#d62728", ls=BSTYLE[X], lw=2.0, label=lab) for X, lab in
                    ((1, "L1 | L2"), (2, "L2 | L3"), (3, "L3 | L4"))]
        fig.tight_layout(rect=(0, 0.13, 1, 1))
        fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, handlelength=1.8, columnspacing=1.0,
                   bbox_to_anchor=(.5, 0.0))
        for ext in ("png", "pdf"):
            fig.savefig(f"{an.OUT}/f14_levels_compact_nonote_gru1.{ext}", dpi=300, bbox_inches="tight", pad_inches=0.02)
        plt.close(fig)
    out(f"  -> {an.OUT}/f14_levels_compact_nonote_gru1.png / .pdf")
    return {f"{sn}_n{n}_d{d}": dict(seen=v[0], unseen=v[1], level=v[2]) for (sn, n, d), v in grid.items()}


def main():
    global G1
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True)
    p.add_argument("--gru1", default="results/toy")
    p.add_argument("--out", default="results/gru1_all")
    a = p.parse_args()
    an.R, G1, an.OUT = a.root.rstrip("/"), a.gru1.rstrip("/"), a.out
    an.path, an.path3 = path, path3  # analysis.k2 / kn3 resolve these at call time
    os.makedirs(a.out, exist_ok=True)
    res = dict(j1=j1(), j2=j2(), j3=j3(), j4=j4(), j5=figures_and_j5())
    with open(f"{a.out}/result.txt", "w") as f:
        f.write("\n".join(an.lines) + "\n")
    with open(f"{a.out}/data.json", "w") as f:
        json.dump(res, f, ensure_ascii=False, default=lambda o: None if o is None else str(o))


if __name__ == "__main__":
    main()
