"""No-delay game (d = 0) next to the delayed game (2026-11-17; no training).

    python -m tankyu.toy.analysis_d0 --root <original run JSONs> [--new results/toy] [--out results/d0]

Runs: d = 0 from <new>/d0_seq (tankyu/toy/grids.py), K = 2, n = 3, 4, 5, 7, held-out (k, (k+2) mod n), five Senders,
seeds 1-20. d >= 1: the four Senders as tankyu/toy/analysis.py reads them from --root (d = 1-3 seeds 1-20, d = 4-8 seeds
1-10), the input-once GRU as tankyu/toy/analysis_gru1_all.py reads it from --new (the 11/16-17 grids).
Output (result.txt sections, data.json, figures 17 cm wide, 9 pt, PNG 300 dpi + PDF):
  D1  d = 0, 1, 2, 3: n x Sender | seen | unseen (mean ± SD, ddof 1) | successes .9 / runs, seeds 1-20
  D2  structure of the succeeded runs (table 3's metrics), d = 0 and d = 1, n pooled, seeds 1-20
  D3  d = 0 -> d = 1 per Sender: change of seen, unseen, successes, unseen of succeeded runs (paired by n and seed)
  D4  values of fig_delay_from0 (d = 0-8; seeds 1-20 for d = 0-3, 1-10 for d = 4-8)
  D5  phase diagram with d = 0 (seeds 1-10, as f14): fig_phase_from0_all (five Senders), fig_phase_from0_2 (GRU, orth)
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

import tankyu.toy.analysis as an
import tankyu.toy.analysis_gru1_all as g1
from tankyu.toy.analysis import BSTYLE, CELL, KS, LVCOL, METRICS, NS, level, load, maj, ms, out

NEW = "results/toy"
ORDER = ("gru", "gru1", "linear", "spec", "orth")
NAME = dict(an.JA, gru1="入力1回GRU")
D08 = list(range(0, 9))


def path(sender, n, d, s):
    if d == 0:
        return f"{NEW}/d0_seq/seq_{CELL[n]}_{'gru1' if sender == 'gru1' else an.ARCH[sender]}/delay0_seed{s}.json"
    return g1.path(sender, n, d, s)


def seeds_of(d):
    return range(1, 21) if d <= 3 else range(1, 11)


def runs(sender, n, d, seeds):
    rs = [load(path(sender, n, d, s)) for s in seeds]
    return [r for r in rs if r], [s for s, r in zip(seeds, rs) if r is None]


def su(rs):
    return [r["seen"]["both"] for r in rs], [r["unseen"]["both"] for r in rs]


def d1():
    out("=" * 100)
    out("D1. K = 2, held-out (k, (k+2) mod n), seeds 1-20; seen / unseen mean ± SD (ddof 1) over all runs; "
        "successes = seen >= .9")
    out("n | Sender | d | seen | unseen | successes .9 / runs | unseen of succeeded")
    res = {}
    for n in NS:
        for sn in ORDER:
            for d in (0, 1, 2, 3):
                rs, miss = runs(sn, n, d, range(1, 21))
                se, un = su(rs)
                u9 = [u for s, u in zip(se, un) if s >= .9]
                res[f"n{n}|{sn}|d{d}"] = dict(seen=se, unseen=un, s9=len(u9), runs=len(rs), unseen_s9=u9, missing=miss)
                out(f"{n} | {NAME[sn]} | {d} | {ms(se)} | {ms(un)} | {len(u9)}/{len(rs)} | {ms(u9)}"
                    + (f"  MISSING seeds {miss}" if miss else ""))
    return res


def d2():
    out("\n" + "=" * 100)
    out("D2. structure (table 3's format): K = 2, n in {3,4,5,7} pooled, seeds 1-20, succeeded runs (seen >= .9)")
    out("    probe = positional probe (naive Bayes over (position, symbol), fit on seen tasks) on the unseen tasks")
    res = {}
    for d in (0, 1):
        out(f"  d = {d}")
        for sn in ORDER:
            ok = [(n, r) for n in NS for r in runs(sn, n, d, range(1, 21))[0] if r["seen"]["both"] >= .9]
            e = {"runs": len(ok), "by_n": {n: sum(x[0] == n for x in ok) for n in NS}}
            for name, f in METRICS:
                e[name] = [f(r) for _, r in ok]
            e["probe_unseen_ing"] = [float((r["probe"][-1] if isinstance(r["probe"], list) else r["probe"])["ing"]["unseen"])
                                     for _, r in ok]
            res[f"d{d}|{sn}"] = e
            out(f"    {NAME[sn]:>6s}: runs {len(ok)} (per n {e['by_n']}) | topsim {ms(e['topsim'])} | probe unseen "
                f"ingredient {ms(e['probe_unseen_ing'])} | probe unseen goal {ms(e['probe_unseen_goal'])} | "
                f"interaction share {ms(e['interaction_share'])}")
    return res


def d3():
    out("\n" + "=" * 100)
    out("D3. d = 0 -> d = 1 (same n and seed, n in {3,4,5,7}, seeds 1-20: 80 pairs per Sender); mean of d=1 minus d=0")
    out("Sender | seen d0 -> d1 (diff) | unseen d0 -> d1 (diff) | successes d0 -> d1 | unseen of succeeded d0 -> d1")
    res = {}
    for sn in ORDER:
        a = {d: {(n, s): load(path(sn, n, d, s)) for n in NS for s in range(1, 21)} for d in (0, 1)}
        keys = [k for k in a[0] if a[0][k] and a[1][k]]
        get = lambda d, f: np.array([f(a[d][k]) for k in keys])
        se0, se1 = get(0, lambda r: r["seen"]["both"]), get(1, lambda r: r["seen"]["both"])
        un0, un1 = get(0, lambda r: r["unseen"]["both"]), get(1, lambda r: r["unseen"]["both"])
        rng = np.random.default_rng(20261117)
        ci = lambda x: np.percentile([rng.choice(x, len(x)).mean() for _ in range(2000)], [2.5, 97.5])
        res[sn] = dict(pairs=len(keys), seen=(se0.mean(), se1.mean()), unseen=(un0.mean(), un1.mean()),
                       s9=(int((se0 >= .9).sum()), int((se1 >= .9).sum())),
                       u9=(float(un0[se0 >= .9].mean()) if (se0 >= .9).any() else None,
                           float(un1[se1 >= .9].mean()) if (se1 >= .9).any() else None),
                       d_unseen_ci=ci(un1 - un0).tolist(), d_seen_ci=ci(se1 - se0).tolist())
        f = lambda v: "—" if v is None else f"{v:.3f}"
        out(f"  {NAME[sn]:>6s} | {se0.mean():.3f} -> {se1.mean():.3f} ({se1.mean() - se0.mean():+.3f} "
            f"[{res[sn]['d_seen_ci'][0]:+.3f}, {res[sn]['d_seen_ci'][1]:+.3f}]) | {un0.mean():.3f} -> {un1.mean():.3f} "
            f"({un1.mean() - un0.mean():+.3f} [{res[sn]['d_unseen_ci'][0]:+.3f}, {res[sn]['d_unseen_ci'][1]:+.3f}]) | "
            f"{res[sn]['s9'][0]} -> {res[sn]['s9'][1]} of {len(keys)} | {f(res[sn]['u9'][0])} -> {f(res[sn]['u9'][1])}")
    out("  [a, b] = 95% percentile interval of the mean paired difference (pair bootstrap, B = 2000)")
    return res


def d4():
    out("\n" + "=" * 100)
    out("D4. fig_delay_from0: K = 2; d = 0-3 seeds 1-20, d = 4-8 seeds 1-10; cell = mean unseen (successes .9 / .5 / runs)")
    an.LABEL["gru1"] = "GRU (input once)"
    an.COLOR["gru1"] = "#7a7a7a"
    an.LINESTYLE["gru1"] = (0, (3, 2))
    an.MARKER["gru1"] = "v"
    st = {n: {sn: {d: an.stats([an.rd(path(sn, n, d, s)) for s in seeds_of(d)]) for d in D08} for sn in ORDER} for n in NS}
    for n in NS:
        out(f" n={n}")
        for d in D08:
            out(f"   d={d} | " + " | ".join(f"{NAME[s]} {an.fmt(st[n][s][d])}" for s in ORDER))
    an.paper_fig(D08, NS, lambda n, sn, d: st[n][sn][d], ORDER, "delay d", [f"n = {n}" for n in NS], "fig_delay_from0",
                 dots=False)
    return st


def phase_grid(senders):
    grid = {}
    for sn in senders:
        for n in KS:
            for d in D08:
                rs = [load(path(sn, n, d, s)) for s in range(1, 11)]
                if not all(rs):
                    grid[(sn, n, d)] = None
                    continue
                se, un = su(rs)
                grid[(sn, n, d)] = (float(np.mean(se)), float(np.mean(un)), maj([level(a, b, n) for a, b in zip(se, un)]))
    return grid


def draw_boundaries(ax, L):
    for X in (1, 2, 3):
        up = L >= X + 1
        for i in range(L.shape[0]):
            for j in range(L.shape[1]):
                if j + 1 < L.shape[1] and up[i, j] != up[i, j + 1]:
                    ax.plot([j + .5, j + .5], [i - .5, i + .5], color="#d62728", ls=BSTYLE[X], lw=2.0, solid_capstyle="butt")
                if i + 1 < L.shape[0] and up[i, j] != up[i + 1, j]:
                    ax.plot([j - .5, j + .5], [i + .5, i + .5], color="#d62728", ls=BSTYLE[X], lw=2.0, solid_capstyle="butt")


TITLE = {"gru": "GRU Sender", "gru1": "GRU Sender (input once)", "linear": "Linear Sender",
         "spec": "Non-expansive linear Sender", "orth": "Orthogonal Sender"}


def phase_fig(grid, senders, name):
    panel = lambda ax, sn, fs: _panel(ax, grid, sn, fs)
    legend = [plt.Rectangle((0, 0), 1, 1, color=LVCOL(X - 1), label=lab) for X, lab in
              ((1, "L1  seen < 1/C"), (2, "L2  seen = 1/C"), (3, "L3  seen > 1/C"), (4, "L4  L3 + unseen ≥ .5"))]
    legend += [Line2D([], [], color="#d62728", ls=BSTYLE[X], lw=2.0, label=lab) for X, lab in
               ((1, "L1 | L2"), (2, "L2 | L3"), (3, "L3 | L4"))]
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 9, "pdf.fonttype": 42, "ps.fonttype": 42}):
        w = 17 / 2.54
        if len(senders) == 2:
            fig, axes = plt.subplots(1, 2, figsize=(w, w * 0.40), sharey=True)
            for ax, sn in zip(axes, senders):
                panel(ax, sn, 8)
            axes[0].set_ylabel("recipe types n")
            fig.tight_layout(rect=(0, 0.13, 1, 1))
            fig.legend(handles=legend, loc="lower center", ncol=4, frameon=False, handlelength=1.8, columnspacing=1.0,
                       bbox_to_anchor=(.5, 0.0))
        else:
            fig, axes = plt.subplots(2, 3, figsize=(w, w * 0.72))
            for k, sn in enumerate(senders):
                ax = axes.flat[k]
                panel(ax, sn, 6)
                if k % 3 == 0:
                    ax.set_ylabel("recipe types n")
            axes.flat[-1].axis("off")
            fig.tight_layout()
            axes.flat[-1].legend(handles=legend, loc="center", ncol=1, frameon=False, handlelength=1.8)
        for ext in ("png", "pdf"):
            fig.savefig(f"{an.OUT}/{name}.{ext}", dpi=300, bbox_inches="tight", pad_inches=0.02)
        plt.close(fig)
    out(f"  -> {an.OUT}/{name}.png / .pdf")


def _panel(ax, grid, sn, fs):
    L = np.array([[grid[(sn, n, d)][2] for d in D08] for n in KS])
    ax.imshow(L, cmap=LVCOL, vmin=.5, vmax=4.5, origin="lower", aspect="auto")
    for i, n in enumerate(KS):
        for j, d in enumerate(D08):
            se, un, _ = grid[(sn, n, d)]
            ax.text(j, i, f"{se:.2f}\n{un:.2f}".replace("0.", "."), ha="center", va="center", fontsize=fs,
                    linespacing=1.0, color="white" if L[i, j] == 4 else "#222222")
    draw_boundaries(ax, L)
    ax.axvline(0.5, color="black", lw=0.8)  # d = 0 is a different game: no walk steps, one decision after the message
    ax.set_xticks(range(len(D08)), D08)
    ax.set_yticks(range(len(KS)), KS)
    ax.set_xlabel("delay d")
    ax.set_title(TITLE[sn], fontsize=9, fontweight="bold")


def d5():
    out("\n" + "=" * 100)
    out("D5. phase diagram with d = 0 (seeds 1-10 as f14): rows n, columns d = 0..8, 'seen/unseen L'")
    grid = phase_grid(ORDER)
    for sn in ORDER:
        out(f"  {NAME[sn]}")
        for n in KS:
            out(f"    n={n}: " + "  ".join("  ---  " if grid[(sn, n, d)] is None else
                                          f"{grid[(sn, n, d)][0]:.2f}/{grid[(sn, n, d)][1]:.2f} L{grid[(sn, n, d)][2]}"
                                          for d in D08))
    if any(v is None for v in grid.values()):
        out("  phase figures NOT drawn: runs missing")
    else:
        phase_fig(grid, ORDER, "fig_phase_from0_all")
        phase_fig(grid, ("gru", "orth"), "fig_phase_from0_2")
    return {f"{sn}_n{n}_d{d}": None if v is None else dict(seen=v[0], unseen=v[1], level=v[2])
            for (sn, n, d), v in grid.items()}


def main():
    global NEW
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True)
    p.add_argument("--new", default="results/toy")
    p.add_argument("--out", default="results/d0")
    a = p.parse_args()
    an.R, an.OUT = a.root.rstrip("/"), a.out
    NEW = g1.G1 = a.new.rstrip("/")
    os.makedirs(a.out, exist_ok=True)
    res = dict(d1=d1(), d2=d2(), d3=d3(), d4=d4(), d5=d5())
    with open(f"{a.out}/result.txt", "w") as f:
        f.write("\n".join(an.lines) + "\n")
    with open(f"{a.out}/data.json", "w") as f:
        json.dump(res, f, ensure_ascii=False, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))


if __name__ == "__main__":
    main()
