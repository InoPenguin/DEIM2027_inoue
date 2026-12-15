"""Every toy-model figure and table of the paper, from the run JSONs of tankyu/toy/grids.py. No training.

    python -m tankyu.toy.analysis [--root results/toy] [--models <root of the .pt files>] [--out results/paper_toy]

--root    run JSONs, <root>/<grid>/<condition>/delay{d}_seed{s}.json
--models  saved models (<grid>/<condition>/delay{d}_seed{s}.pt) for the eigen-angles of the orthogonal A (C3) and, for
          runs whose JSON has no interaction share (original K >= 3 runs), C2; default = --root
--out     result.txt (all tables), data.json (all numbers), the figures (.png 300 dpi + .pdf, 17 cm wide, 9 pt)

Figures
  fig_rq2_delay[_nodots]                       RQ2: K = 2, unseen accuracy / success rate vs d, n = 3, 4, 5, 7, seeds 1-20
  fig_rq3_attributes[_nodots]                  RQ3: n = 3, vs K = 2-5, d = 1-3, seeds 1-10
  fig_rq3_attributes_nodots_s20[_k2-4]         the same with seeds 1-20 (K = 5: seeds 1-10)
  f14_levels_compact[_nonote]                  phase diagram (GRU / orthogonal, n x d, levels L1-L4), seeds 1-10
Tables (sections of result.txt)
  T1 d = 1 comparison, T2 message structure (d = 1), T3 / T4 the values of the RQ2 / RQ3 figures, T5 linear comparison
  (preregistered replication) and its frozen test, T6 optimizers (n = 4 and per n) with the lr selection,
  A1 d = 1 paired differences, A2 unseen of succeeded runs per (n, d), A3 entropy below .01 at d >= 4, B1 RQ3 with 20
  seeds, B2 K = 4 trained on 18 tasks, C1 structure per d, C2 structure per K, C3 eigen-angles of the orthogonal A.
Conventions: success = seen accuracy >= 0.9 (0.5 where stated); unseen = greedy accuracy on the held-out tasks with every
attribute right; SD with ddof = 1. Merged from the analysis scripts of tankyu2026 (eval_rq_factor.py, paper_1113.py,
rq_support_1113.py, struct_1115.py, a3_detail_1115.py, opt_by_n_1113.py, select_opt_lr.py, eval_linctl_prereg.py) with
their output formats unchanged.
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D

from tankyu.toy.game import LinearSender, Sender, interaction_share, onehot_tasks

R, MODELS, OUT = "results/toy", None, "results/paper_toy"
ORDER = ("gru", "linear", "spec", "orth")
RQ3S = ("gru", "linear", "orth")
LABEL = {"gru": "GRU", "linear": "Linear", "spec": "Non-expansive linear", "orth": "Orthogonal"}
JA = {"gru": "GRU", "linear": "線形", "spec": "非拡大線形", "orth": "直交"}
COLOR = {"gru": "#7a7a7a", "linear": "#e69f00", "spec": "#009e73", "orth": "#0072b2"}  # Okabe-Ito
MARKER = {"gru": "o", "linear": "^", "spec": "s", "orth": "D"}
LINESTYLE = {}  # solid unless set (tankyu/toy/analysis_gru1_all.py draws the input-once GRU dashed)
ARCH = {"gru": "gru", "linear": "lin_nofb", "spec": "spec_nofb", "orth": "orth_nofb"}
CELL = {3: "n3", 4: "n4", 5: "k5m1", 7: "n7"}
COND3 = {2: "a2n3sum", 3: "a3n3", 4: "a4n3", 5: "a5n3"}
GRID3 = {2: "a2n3_sum", 3: "a3_tasks", 4: "attr_a4n3", 5: "attr_a5n3"}
NS = (3, 4, 5, 7)
S1, S2 = 0.9, 0.5
lines = []


def out(s=""):
    print(s)
    lines.append(s)


# ---------------------------------------------------------------- loading
def load(p):
    return json.load(open(p)) if os.path.exists(p) else None


def path(sender, n, d, s, grid=None):
    """K = 2, held-out (k, (k+2) mod n): seeds 1-10 seq_count (GRU / orth) or linctl_main, seeds 11-20 linctl_prereg"""
    if grid is None:
        grid = "linctl_prereg" if s >= 11 else ("seq_count" if sender in ("gru", "orth") else "linctl_main")
    return f"{R}/{grid}/seq_{CELL[n]}_{ARCH[sender]}/delay{d}_seed{s}.json"


def path3(sender, K, d, s):
    """n = 3, held-out sum = 0: seeds 1-10 the per-K grids, seeds 11-20 rq3_s11_20 (K = 2-4)"""
    if sender == "spec" and K > 2:
        return None
    g = GRID3[K] if s <= 10 else "rq3_s11_20"
    return f"{R}/{g}/{COND3[K]}_{ARCH[sender]}/delay{d}_seed{s}.json"


def rd(p):
    r = load(p) if p else None
    if r is None:
        return None
    ts = r.get("train_successes")
    return {"unseen": r["unseen"]["both"], "seen": r["seen"]["both"], "succ_total": int(np.sum(ts)) if ts is not None else None}


def k2(sender, n, d, s):
    return rd(path(sender, n, d, s))


def kn3(sender, K, d, s):
    return rd(path3(sender, K, d, s))


def ms(v):
    v = np.asarray(v, float)
    if len(v) == 0:
        return "—"
    return f"{v.mean():.3f} ± {v.std(ddof=1):.3f}" if len(v) > 1 else f"{v.mean():.3f}（1試行）"


def stats(runs):
    runs = [r for r in runs if r is not None]
    if not runs:
        return None
    u = np.array([r["unseen"] for r in runs])
    se = np.array([r["seen"] for r in runs])
    m9, m5 = se >= S1, se >= S2
    return dict(n=len(runs), unseen=float(u.mean()), unseen_sd=float(u.std(ddof=1)) if len(u) > 1 else 0.0,
                s9=int(m9.sum()), s5=int(m5.sum()), u_s9=float(u[m9].mean()) if m9.any() else None,
                u_s5=float(u[m5].mean()) if m5.any() else None, u_all=u.tolist(), seen_all=se.tolist())


def fmt(st):
    return "  —  " if st is None else f"{st['unseen']:.3f} ({st['s9']}/{st['s5']}/{st['n']})"


# per-run structure metrics; the original K = 2 script stored one value per Sender in a list
METRICS = (("topsim", lambda r: float(np.mean(r["topsim"]))),
           ("probe_unseen_goal", lambda r: float((r["probe"][-1] if isinstance(r["probe"], list) else r["probe"])["goal"]["unseen"])),
           ("interaction_share", lambda r: float(np.mean(r["interaction_share"]))))


def load_sender(pt):
    """Sender of a saved run: game.py ({"sender", "args"}), or the original signaling.py ({"senders": [..]}) /
    signaling3.py ({"sender"}) checkpoints (same parameter names)."""
    ck = torch.load(pt, map_location="cpu", weights_only=False)
    a = ck["args"]
    kind = a.get("sender") or {"gru": "gru", "stateful_linear_nofb": "linear", "stateful_linear_spec_nofb": "spec",
                                "stateful_linear_orth_nofb": "orth"}[a["sender_arch"]]
    K = a.get("n_attr", 2)
    sd = ck["senders"][0] if "senders" in ck else ck["sender"]
    V = a.get("vocab") or a["n"]
    snd = Sender(K * a["n"], V, a["hidden"]) if kind == "gru" else LinearSender(K * a["n"], V, a["hidden"], kind)
    snd.load_state_dict(sd)
    snd.eval()
    return snd


def steps_of(r):
    return len(next(iter(r["messages"].values())))


# ---------------------------------------------------------------- figures
def paper_fig(xs, panels, getter, senders, xlabel, titles, name, dots=True, vline=None):
    """2 rows (unseen accuracy with per-run dots / success rate seen >= 0.9) x len(panels) columns, 17 cm wide, 9 pt, one
    legend below, y in [0, 1], PDF with embedded TrueType fonts"""
    with plt.rc_context({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "xtick.labelsize": 9,
                         "ytick.labelsize": 9, "legend.fontsize": 9, "pdf.fonttype": 42, "ps.fonttype": 42}):
        w = 17 / 2.54
        fig, axes = plt.subplots(2, len(panels), figsize=(w, w * 0.52), sharey=True, sharex=True)
        for j, (p, t) in enumerate(zip(panels, titles)):
            span = max(xs) - min(xs)
            for i, sn in enumerate(senders):
                pts = [(x, getter(p, sn, x)) for x in xs]
                pts = [(x, st) for x, st in pts if st]
                if not pts:
                    continue
                px = [x for x, _ in pts]
                off = (i - (len(senders) - 1) / 2) * 0.04 * span
                ax = axes[0, j]
                for x, st in (pts if dots else []):
                    v = np.array(st["u_all"])
                    ax.scatter(x + off + np.linspace(-0.012, 0.012, len(v)) * span, v, s=7, color=COLOR[sn],
                               alpha=0.35, marker=MARKER[sn], lw=0, zorder=2)
                ls = LINESTYLE.get(sn, "-")
                ax.plot(px, [st["unseen"] for _, st in pts], color=COLOR[sn], marker=MARKER[sn], ms=5, lw=1.6, ls=ls,
                        label=LABEL[sn], zorder=3)
                axes[1, j].plot(px, [st["s9"] / st["n"] for _, st in pts], color=COLOR[sn], marker=MARKER[sn],
                                ms=5, lw=1.6, ls=ls, label=LABEL[sn], zorder=3)
            axes[0, j].set_title(t)
            axes[1, j].set_xlabel(xlabel)
            for r in (0, 1):
                ax = axes[r, j]
                ax.set_ylim(-0.04, 1.04)
                ax.set_yticks([0, 0.5, 1])
                ax.set_xticks(xs)
                ax.grid(alpha=0.3)
                if vline is not None:
                    ax.axvline(vline, color="black", lw=0.6)
        axes[0, 0].set_ylabel("Unseen accuracy")
        axes[1, 0].set_ylabel("Success rate\n(seen ≥ 0.9)")
        h, l = axes[0, 0].get_legend_handles_labels()
        fig.tight_layout(rect=(0, 0.07, 1, 1))
        fig.legend(h, l, loc="lower center", ncol=len(senders), frameon=False, bbox_to_anchor=(0.5, 0.0))
        for ext in ("png", "pdf"):
            fig.savefig(f"{OUT}/{name}.{ext}", dpi=300, bbox_inches="tight", pad_inches=0.02)
        plt.close(fig)
    out(f"  -> {OUT}/{name}.png / .pdf")


def figures():
    out("=" * 100)
    out("PAPER FIGURES: values plotted. cell = mean unseen (successes seen>=0.9 / seen>=0.5 / runs)")
    pooled = {n: {sn: {d: stats([k2(sn, n, d, s) for s in range(1, 21)]) for d in (1, 2, 3)} for sn in ORDER} for n in NS}
    out("\nfig_rq2_delay (T3): K = 2, seeds 1-20 pooled (20 runs per point)")
    for n in NS:
        out(f" n={n}: d | " + " | ".join(f"{JA[s]:>18s}" for s in ORDER))
        for d in (1, 2, 3):
            out(f"   d={d} | " + " | ".join(f"{fmt(pooled[n][s][d]):>18s}" for s in ORDER))
    for dots, name in ((True, "fig_rq2_delay"), (False, "fig_rq2_delay_nodots")):
        paper_fig([1, 2, 3], NS, lambda n, sn, d: pooled[n][sn][d], ORDER, "delay d", [f"n = {n}" for n in NS], name, dots)
    Ks = [2, 3, 4, 5]
    t3 = {d: {sn: {K: stats([kn3(sn, K, d, s) for s in range(1, 11)]) for K in Ks} for sn in RQ3S} for d in (1, 2, 3)}
    out("\nfig_rq3_attributes (T4): n = 3, held-out sum = 0 (mod 3) for every K, seeds 1-10")
    for d in (1, 2, 3):
        out(f" d={d}: K | " + " | ".join(f"{JA[s]:>18s}" for s in RQ3S))
        for K in Ks:
            out(f"   K={K} | " + " | ".join(f"{fmt(t3[d][s][K]):>18s}" for s in RQ3S))
    for dots, name in ((True, "fig_rq3_attributes"), (False, "fig_rq3_attributes_nodots")):
        paper_fig(Ks, (1, 2, 3), lambda d, sn, K: t3[d][sn][K], RQ3S, "number of attributes K",
                  [f"d = {d}" for d in (1, 2, 3)], name, dots)
    out("\nfig_rq3_attributes_nodots_s20: n = 3, held-out sum = 0, K = 2-4 seeds 1-20 (1-10 + rq3_s11_20), "
        "K = 5 seeds 1-10 (attr_a5n3; no seeds 11-20)")
    t20 = {d: {sn: {K: stats([kn3(sn, K, d, s) if (s <= 10 or K < 5) else None for s in range(1, 21)]) for K in Ks}
               for sn in RQ3S} for d in (1, 2, 3)}
    for d in (1, 2, 3):
        out(f" d={d}: K | " + " | ".join(f"{JA[s]:>18s}" for s in RQ3S))
        for K in Ks:
            out(f"   K={K} | " + " | ".join(f"{fmt(t20[d][s][K]):>18s}" for s in RQ3S))
    paper_fig(Ks, (1, 2, 3), lambda d, sn, K: t20[d][sn][K], RQ3S, "number of attributes K",
              [f"d = {d}" for d in (1, 2, 3)], "fig_rq3_attributes_nodots_s20", dots=False)
    paper_fig(Ks[:3], (1, 2, 3), lambda d, sn, K: t20[d][sn][K], RQ3S, "number of attributes K",
              [f"d = {d}" for d in (1, 2, 3)], "fig_rq3_attributes_nodots_s20_k2-4", dots=False)
    return {"rq2_delay": pooled, "rq3_attributes": t3, "rq3_attributes_s20": t20}


# ---------------------------------------------------------------- phase diagram
KS, DS = [3, 4, 5, 7], list(range(1, 9))
LVCOL = ListedColormap(["#d9d9d9", "#fde0c5", "#9ecae1", "#3182bd"])  # L1..L4
BSTYLE = {1: "-", 2: (0, (5, 2.5)), 3: (0, (1.2, 1.6))}


def level(seen, unseen, n):
    """L1 no seen task right; L2 exactly one (= 1/C, C = n (n - 1) seen tasks); L3 more; L4 L3 and unseen >= .5"""
    right = int(round(seen * n * (n - 1)))
    if right >= 2:
        return 4 if unseen >= .5 else 3
    return 1 if right == 0 else 2


def maj(lv):
    """highest level reached by at least half of the runs"""
    L = 1
    for X in (2, 3, 4):
        if np.mean(np.array(lv) >= X) >= .5:
            L = X
    return L


def draw_boundaries(ax, L):
    for X in (1, 2, 3):
        up = L >= X + 1
        for i in range(len(KS)):
            for j in range(len(DS)):
                if j + 1 < len(DS) and up[i, j] != up[i, j + 1]:
                    ax.plot([j + .5, j + .5], [i - .5, i + .5], color="#d62728", ls=BSTYLE[X], lw=2.0, solid_capstyle="butt")
                if i + 1 < len(KS) and up[i, j] != up[i + 1, j]:
                    ax.plot([j - .5, j + .5], [i + .5, i + .5], color="#d62728", ls=BSTYLE[X], lw=2.0, solid_capstyle="butt")


def phase():
    out("\n" + "=" * 100)
    out("phase diagram f14_levels_compact: seq_count runs (REINFORCE, entropy .01), seeds 1-10")
    grid = {}
    for sn in ("gru", "orth"):
        for n in KS:
            for d in DS:
                rs = [load(path(sn, n, d, s, "seq_count")) for s in range(1, 11)]
                assert all(rs), (sn, n, d)
                se = [r["seen"]["both"] for r in rs]
                un = [r["unseen"]["both"] for r in rs]
                grid[(sn, n, d)] = (float(np.mean(se)), float(np.mean(un)), maj([level(a, b, n) for a, b in zip(se, un)]))
    for sn in ("gru", "orth"):
        out(f"  {JA[sn]}: rows n, columns d=1..8, 'seen/unseen L'")
        for n in KS:
            out(f"    n={n}: " + "  ".join(f"{grid[(sn, n, d)][0]:.2f}/{grid[(sn, n, d)][1]:.2f} L{grid[(sn, n, d)][2]}" for d in DS))
    for note in (True, False):
        with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 9, "pdf.fonttype": 42, "ps.fonttype": 42}):
            w = 17 / 2.54
            fig, axes = plt.subplots(1, 2, figsize=(w, w * 0.40), sharey=True)
            for ax, (sn, name) in zip(axes, (("gru", "GRU Sender"), ("orth", "Orthogonal Sender"))):
                L = np.array([[grid[(sn, n, d)][2] for d in DS] for n in KS])
                ax.imshow(L, cmap=LVCOL, vmin=.5, vmax=4.5, origin="lower", aspect="auto")
                for i, n in enumerate(KS):
                    for j, d in enumerate(DS):
                        se, un, _ = grid[(sn, n, d)]
                        ax.text(j, i, f"{se:.2f}\n{un:.2f}".replace("0.", "."), ha="center", va="center", fontsize=9,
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
            fig.tight_layout(rect=(0, 0.17 if note else 0.13, 1, 1))
            fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, handlelength=1.8, columnspacing=1.0,
                       bbox_to_anchor=(.5, 0.04 if note else 0.0))
            if note:
                fig.text(.5, 0.0, "cell: seen (top) / unseen (bottom), mean of 10 runs; colour = level reached by ≥ half of "
                         "the runs", ha="center", fontsize=9, color="#555555")
            name = "f14_levels_compact" + ("" if note else "_nonote")
            for ext in ("png", "pdf"):
                fig.savefig(f"{OUT}/{name}.{ext}", dpi=300, bbox_inches="tight", pad_inches=0.02)
            plt.close(fig)
            out(f"  -> {OUT}/{name}.png / .pdf")
    return {f"{sn}_n{n}_d{d}": dict(seen=v[0], unseen=v[1], level=v[2]) for (sn, n, d), v in grid.items()}


# ---------------------------------------------------------------- T1 / T2
def table_d1():
    out("\n" + "=" * 100)
    out("T1. RQ1 d = 1 table: K = 2, d = 1, seeds 1-20 pooled (20 runs per cell)")
    out("cell: unseen (all 20) | successes .9/.5 | unseen of .9-succeeded (mean ± SD, ddof 1) | seen (all 20)")
    res = {}
    for n in NS:
        for sn in ORDER:
            rs = [load(path(sn, n, 1, s)) for s in range(1, 21)]
            missing = sum(r is None for r in rs)
            rs = [r for r in rs if r]
            u = [r["unseen"]["both"] for r in rs]
            se = [r["seen"]["both"] for r in rs]
            u9 = [r["unseen"]["both"] for r in rs if r["seen"]["both"] >= .9]
            s5 = sum(r["seen"]["both"] >= .5 for r in rs)
            res[f"n{n}_{sn}"] = dict(runs=len(rs), missing=missing, unseen=float(np.mean(u)), s9=len(u9), s5=int(s5),
                                     unseen_s9=[float(x) for x in u9], seen=float(np.mean(se)))
            out(f"  n={n} {JA[sn]:>6s}: {np.mean(u):.3f} | {len(u9)}/{s5} of {len(rs)} | {ms(u9)} | {np.mean(se):.3f}"
                + (f"  MISSING {missing}" if missing else ""))
    return res


def table_structure():
    out("\n" + "=" * 100)
    out("T2. RQ1 structure: K = 2, d = 1, n in {3,4,5,7} pooled, seeds 1-20, succeeded runs (seen >= .9) only")
    res = {}
    for sn in ORDER:
        rs = [(n, s, load(path(sn, n, 1, s))) for n in NS for s in range(1, 21)]
        ok = [(n, s, r) for n, s, r in rs if r and r["seen"]["both"] >= .9]
        res[sn] = {"runs": len(ok), "by_n": {n: sum(x[0] == n for x in ok) for n in NS},
                   "seeds_1_10": sum(x[1] <= 10 for x in ok), "seeds_11_20": sum(x[1] >= 11 for x in ok)}
        for name, f in METRICS:
            res[sn][name] = [f(r) for _, _, r in ok]
        res[sn]["per_run"] = [dict(n=n, seed=s, **{m: f(r) for m, f in METRICS}) for n, s, r in ok]
        out(f"  {JA[sn]:>6s}: runs {len(ok)} (per n {res[sn]['by_n']}; seeds 1-10: {res[sn]['seeds_1_10']}, "
            f"11-20: {res[sn]['seeds_11_20']})")
        for name, _ in METRICS:
            out(f"      {name:>18s}: {ms(res[sn][name])}")
        if len(ok) < 5:
            for p in res[sn]["per_run"]:
                out(f"        n={p['n']} seed={p['seed']}: " + " ".join(f"{m} {p[m]:.3f}" for m, _ in METRICS))
    return res


# ---------------------------------------------------------------- T5 linear comparison + preregistered test
PR_CELLS = [(c, d) for c in ("n3", "n4", "k5m1", "n7") for d in (1, 2, 3)]
PR_SEEDS = list(range(11, 21))
PR_SENDERS = {"gru": "gru", "orth": "orth_nofb", "linear": "lin_nofb", "spec": "spec_nofb"}
B, ALPHA, PR_RNG = 2000, 0.05, 20261105


def boot(diffs, rng):
    """mean over strata of the per-stratum mean paired difference; stratified pair bootstrap, percentile interval"""
    est = float(np.mean([x.mean() for x in diffs]))
    bs = [np.mean([rng.choice(x, len(x)).mean() for x in diffs]) for _ in range(B)]
    return est, float(np.percentile(bs, 100 * ALPHA / 2)), float(np.percentile(bs, 100 * (1 - ALPHA / 2)))


def table_linctl():
    out("\n" + "=" * 100)
    out("T5. linear comparison, preregistered replication (linctl_prereg, seeds 11-20), n in {3,4,5,7} equal weight")
    out("cell: mean unseen over 40 runs (successes .9 / 40); d = 1-3 pooled: mean over 120 runs (successes / 120)")
    res = {}
    for sn in ORDER:
        res[sn] = {}
        for d in (1, 2, 3, "all"):
            ds = (1, 2, 3) if d == "all" else (d,)
            rs = [load(path(sn, n, dd, s, "linctl_prereg")) for n in NS for dd in ds for s in range(11, 21)]
            assert all(rs)
            u = [r["unseen"]["both"] for r in rs]
            u9 = [r["unseen"]["both"] for r in rs if r["seen"]["both"] >= .9]
            res[sn][str(d)] = dict(runs=len(rs), unseen=float(np.mean(u)), s9=len(u9),
                                   unseen_s9=float(np.mean(u9)) if u9 else None,
                                   share_s9_ge5=float(np.mean(np.array(u9) >= .5)) if u9 else None)
    for d in ("1", "2", "3", "all"):
        out(f"  d={d:>3s}: " + " | ".join(f"{JA[sn]} {res[sn][d]['unseen']:.6f} ({res[sn][d]['s9']}/{res[sn][d]['runs']})"
                                          for sn in ORDER))
    # frozen preregistered test (tankyu2026 tankyu/toy/eval_linctl_prereg.py, prereg Graph/2026-11-05/toy_linctl/)
    out("\nT5b. preregistered test (frozen 2026-11-05): 12 cells (n x d) equal weight, pairs = same (cell, seed), "
        f"stratified pair bootstrap B = {B}, RNG {PR_RNG}")
    y, seen = {}, {}
    for lab, s in PR_SENDERS.items():
        for c, d in PR_CELLS:
            for sd in PR_SEEDS:
                r = load(f"{R}/linctl_prereg/seq_{c}_{s}/delay{d}_seed{sd}.json")
                if r:
                    y[lab, c, d, sd], seen[lab, c, d, sd] = r["unseen"]["both"], r["seen"]["both"]
    succ = {k: float(v >= S1) for k, v in seen.items()}
    paired = lambda v, a, b: [np.array([v[a, c, d, s] - v[b, c, d, s] for s in PR_SEEDS if (a, c, d, s) in v and (b, c, d, s) in v])
                              for c, d in PR_CELLS]
    verdict = lambda lo, hi: "supported" if lo > 0 else ("reversed" if hi < 0 else "not detected")
    rng = np.random.default_rng(PR_RNG)
    out(f"  runs found {len(y)} / 480")
    for lab in PR_SENDERS:
        v = [y[k] for k in y if k[0] == lab]
        out(f"  {lab:7s} {np.mean(v):.3f}  successes {int(sum(succ[k] for k in succ if k[0] == lab))}/{len(v)}")
    pr = {}
    for h, a, b in (("H1", "orth", "linear"), ("H2", "linear", "gru")):
        diffs = paired(y, a, b)
        est, lo, hi = boot(diffs, rng)
        pr[h] = (est, lo, hi)
        out(f"  {h} {a} - {b}: {est:+.3f} [{lo:+.3f}, {hi:+.3f}] n pairs {sum(len(x) for x in diffs)} -> {verdict(lo, hi)}")
    for h, a, b in (("S1", "orth", "spec"), ("S2", "spec", "gru")):
        pr[h] = boot(paired(y, a, b), rng)
        out(f"  {h} unseen, {a} - {b}: {pr[h][0]:+.3f} [{pr[h][1]:+.3f}, {pr[h][2]:+.3f}]")
    pr["S3"] = boot(paired(succ, "orth", "linear"), rng)
    out(f"  S3 success rate (seen >= 0.9), orth - linear: {pr['S3'][0]:+.3f} [{pr['S3'][1]:+.3f}, {pr['S3'][2]:+.3f}]")
    for lab in PR_SENDERS:
        v = [y[k] for k in y if k[0] == lab and succ[k]]
        out(f"  S4 {lab:7s} unseen among succeeded runs: " + (f"{np.mean(v):.3f} (n {len(v)}, share >= .5: "
                                                             f"{np.mean(np.array(v) >= .5):.2f})" if v else "- (n 0)"))
    res["prereg"] = pr
    return res


# ---------------------------------------------------------------- T6 optimizers
OPTS = (("Adam (lr 1e-3)", "seq_count"), ("AdamW (lr 1e-3)", "opt_main_adamw"), ("RMSprop (lr 3e-3)", "opt_main_rmsprop"),
        ("SGD+momentum (lr 0.1)", "opt_main_sgdm"), ("SGD (lr 1)", "opt_main_sgd"))
OPT_LRS = {"sgd": ["0.01", "0.03", "0.1", "0.3", "1"], "sgdm": ["0.001", "0.003", "0.01", "0.03", "0.1"],
           "rmsprop": ["0.0001", "0.0003", "0.001", "0.003"]}


def table_opt():
    out("\n" + "=" * 100)
    out("T6a. lr selection (rule frozen 2026-11-04: per optimizer the lr with the highest mean SEEN accuracy over the 48"
        " opt_sel runs, both Senders pooled; ties within 0.01 -> smaller lr; unseen not read)")
    import glob
    res = {"lr_selection": {}}
    for o, lrs in OPT_LRS.items():
        rows = []
        for lr in lrs:
            fs = glob.glob(f"{R}/opt_sel_{o}_lr{lr}/*/delay*_seed*.json")
            seen = [json.load(open(f))["seen"]["both"] for f in fs]
            m = sum(seen) / len(seen) if seen else float("nan")
            rows.append((float(lr), lr, m, len(seen)))
            out(f"  {o}\tlr={lr}\tseen={m:.3f}\tn={len(seen)}")
        best = max(r[2] for r in rows)
        pick = min(r for r in rows if r[2] >= best - 0.01)
        res["lr_selection"][o] = pick[1]
        out(f"    -> {o}: lr {pick[1]}" + ("  (EDGE of the grid)" if pick[1] in (lrs[0], lrs[-1]) else ""))
    out("\nT6b. optimizers: K = 2, n = 4, d = 1, seeds 1-10 (10 runs each)")
    out("cell: successes .9 | unseen of .9-succeeded (mean ± SD) | successes .5 | unseen of .5-succeeded | unseen all")
    for sn in ("gru", "orth"):
        for lab, g in OPTS:
            rs = [load(path(sn, 4, 1, s, g)) for s in range(1, 11)]
            assert all(rs), (sn, g)
            u = [r["unseen"]["both"] for r in rs]
            u9 = [r["unseen"]["both"] for r in rs if r["seen"]["both"] >= .9]
            u5 = [r["unseen"]["both"] for r in rs if r["seen"]["both"] >= .5]
            res[f"{sn}|{lab}"] = dict(runs=10, s9=len(u9), unseen_s9=u9, s5=len(u5), unseen_s5=u5, unseen=float(np.mean(u)))
            out(f"  {JA[sn]:>4s} {lab:>22s}: {len(u9)}/10 | {ms(u9)} | {len(u5)}/10 | {ms(u5)} | {np.mean(u):.3f}")
    out("\nT6c. optimizers per n: K = 2, d = 1, seeds 1-10 (10 runs per row); held-out (k, (k+2) mod n)")
    out("n | Sender | optimizer (lr) | successes .9 | unseen of .9-succeeded (mean ± SD) | successes .5 | unseen all (mean)")
    for n in NS:
        for sn in ("gru", "orth"):
            for lab, g in (("Adam", "seq_count"), ("SGD", "opt_main_sgd"), ("AdamW", "opt_main_adamw"),
                           ("RMSprop", "opt_main_rmsprop"), ("SGD+momentum", "opt_main_sgdm")):
                rs = [load(path(sn, n, 1, s, g)) for s in range(1, 11)]
                assert all(rs), (n, sn, g)
                lr = rs[0]["args"]["lr"]
                u = [r["unseen"]["both"] for r in rs]
                u9 = [r["unseen"]["both"] for r in rs if r["seen"]["both"] >= .9]
                s5 = sum(r["seen"]["both"] >= .5 for r in rs)
                res[f"n{n}|{sn}|{lab}"] = dict(lr=lr, runs=10, s9=len(u9), unseen_s9=u9, s5=int(s5), unseen=float(np.mean(u)))
                out(f"{n} | {sn:>4s} | {lab} (lr {lr:g}) | {len(u9)}/10 | {ms(u9)} | {s5}/10 | {np.mean(u):.3f}")
        out()
    return res


# ---------------------------------------------------------------- A1-A3
def a1():
    out("\n" + "=" * 100)
    out("A1 (EXPLORATORY: d = 1 chosen after the results). K = 2, d = 1, seeds 1-20; pairs = same (n, seed);")
    out(f"   estimator / interval as the frozen prereg test (n-stratified pair bootstrap, B = {B}, percentile 95%), RNG 20261113")
    rng = np.random.default_rng(20261113)
    y = {(sn, n, s): load(path(sn, n, 1, s))["unseen"]["both"] for sn in ORDER for n in NS for s in range(1, 21)}
    res = {}
    for a, b in (("orth", "linear"), ("linear", "gru"), ("orth", "spec"), ("orth", "gru")):
        diffs = {n: np.array([y[a, n, s] - y[b, n, s] for s in range(1, 21)]) for n in NS}
        r = {str(n): boot([diffs[n]], rng) for n in NS}
        r["pooled"] = boot([diffs[n] for n in NS], rng)
        res[f"{a}-{b}"] = r
        out(f"  {JA[a]} - {JA[b]}: pooled {r['pooled'][0]:+.3f} [{r['pooled'][1]:+.3f}, {r['pooled'][2]:+.3f}] (80 pairs) | "
            + " | ".join(f"n={n} {r[str(n)][0]:+.3f} [{r[str(n)][1]:+.3f}, {r[str(n)][2]:+.3f}]" for n in NS))
    return res


def a2():
    out("\n" + "=" * 100)
    out("A2. K = 2, d = 1-3, seeds 1-20 (20 runs per cell): unseen of the .9-succeeded runs (mean ± SD, runs); all-run mean")
    res = {}
    for n in NS:
        for d in (1, 2, 3):
            row = []
            for sn in ORDER:
                rs = [load(path(sn, n, d, s)) for s in range(1, 21)]
                u9 = [r["unseen"]["both"] for r in rs if r["seen"]["both"] >= .9]
                res[f"n{n}_d{d}_{sn}"] = dict(s9=len(u9), unseen_s9=u9, unseen=float(np.mean([r["unseen"]["both"] for r in rs])))
                row.append(f"{JA[sn]} {ms(u9)} ({len(u9)}) all {res[f'n{n}_d{d}_{sn}']['unseen']:.3f}")
            out(f"  n={n} d={d}: " + " | ".join(row))
    return res


ENT_GRIDS = [("seq_count", "0.01"), ("e0003_seq", "0.003"), ("e0001_seq", "0.001"), ("e0_seq", "0")]


def a3():
    """Type A = seen < .5 and fewer than 1000 rewarded training episodes in all 10,000 updates."""
    out("\n" + "=" * 100)
    out("A3. d >= 4 under lower / other entropy; cell: runs | type A | successes .9 / .5 | unseen of .9-succeeded")
    res, detail = {}, []
    grids = [(g, n) for g, _ in ENT_GRIDS for n in NS] + [(f"pr_k{n}_r{rho}", n) for n in NS for rho in (4, 8, 16)]
    for g, n in grids:
        for sn in ("gru", "orth"):
            cells = []
            for d in range(4, 9):
                rs = [load(path(sn, n, d, s, g)) for s in range(1, 11)]
                rs = [r for r in rs if r]
                if not rs:
                    continue
                S = [int(np.sum(r["train_successes"])) for r in rs]
                typeA = sum(r["seen"]["both"] < .5 and x < 1000 for r, x in zip(rs, S))
                u9 = [r["unseen"]["both"] for r in rs if r["seen"]["both"] >= .9]
                s5 = sum(r["seen"]["both"] >= .5 for r in rs)
                u = float(np.mean([r["unseen"]["both"] for r in rs]))
                ent = rs[0]["args"]["entropy"]
                res[f"{g}|n{n}|{sn}|d{d}"] = dict(beta=ent, runs=len(rs), typeA=int(typeA), s9=len(u9), s5=int(s5),
                                                 unseen_s9=u9, unseen=u)
                if u9 or s5 or d <= 6:
                    out(f"  {g:>10s} beta {ent:<9.6g} n={n} {JA[sn]:>4s} d={d}: {len(rs)} | A {typeA} | {len(u9)}/{s5} | {ms(u9)}")
                cells.append(f"d{d} {len(u9)}/{len(rs)} {u:.2f} A{typeA}")
            if cells:
                detail.append(f"{g:>10s} beta {ent:<9.6g} n={n} {sn:>4s}: " + " | ".join(cells))
    out("\nA3 detail: per (grid, n, Sender): d, successes .9 / runs, mean unseen over ALL runs, type A count")
    for x in detail:
        out(x)
    return res


# ---------------------------------------------------------------- B1 / B2
def b_tables():
    out("\n" + "=" * 100)
    out("B1. fig_rq3_attributes cells, seeds 1-20 (1-10 + 11-20 rq3_s11_20); n = 3, held-out sum = 0")
    out("cell: mean unseen (successes .9 / .5 / runs) | unseen of .9-succeeded (mean ± SD)")
    res = {"b1": {}, "b2": {}}
    for d in (1, 2, 3):
        for K in (2, 3, 4):
            cells = []
            for sn in RQ3S:
                st = stats([kn3(sn, K, d, s) for s in range(1, 21)])
                u9 = [u for u, se in zip(st["u_all"], st["seen_all"]) if se >= .9]
                res["b1"][f"d{d}_K{K}_{sn}"] = dict(n=st["n"], unseen=st["unseen"], s9=st["s9"], s5=st["s5"], unseen_s9=u9)
                cells.append(f"{JA[sn]} {st['unseen']:.3f} ({st['s9']}/{st['s5']}/{st['n']}) | {ms(u9)}")
            out(f"  d={d} K={K}: " + "  ||  ".join(cells))
    out("\n" + "=" * 100)
    out("B2. n = 3, held-out sum = 0 (27 of 81 for K = 4): K = 3 (18 training tasks) vs K = 4 trained on 18 of")
    out("    the 54 other tasks (rq3_sub18, sum_subset); seeds 1-10; cell as B1; 'rest' = mean accuracy on the 36 unused")
    for d in (1, 2, 3):
        for sn in RQ3S:
            st3 = stats([kn3(sn, 3, d, s) for s in range(1, 11)])
            rs = [load(f"{R}/rq3_sub18/a4n3sub18_{ARCH[sn]}/delay{d}_seed{s}.json") for s in range(1, 11)]
            rs = [r for r in rs if r]
            assert all(len(r["train_tasks"]) == 18 and len(r["test_tasks"]) == 27 for r in rs)
            u = [r["unseen"]["both"] for r in rs]
            u9 = [r["unseen"]["both"] for r in rs if r["seen"]["both"] >= .9]
            s5 = sum(r["seen"]["both"] >= .5 for r in rs)
            rest = [r["unseen_all"]["both"] for r in rs if "unseen_all" in r]
            u9_3 = [x for x, se in zip(st3["u_all"], st3["seen_all"]) if se >= .9]
            res["b2"][f"d{d}_{sn}"] = dict(K3=dict(unseen=st3["unseen"], s9=st3["s9"], s5=st3["s5"], n=st3["n"], unseen_s9=u9_3),
                                           K4_18=dict(unseen=float(np.mean(u)) if u else None, s9=len(u9), s5=int(s5),
                                                      n=len(rs), unseen_s9=u9, rest=float(np.mean(rest)) if rest else None))
            out(f"  d={d} {JA[sn]:>4s}: K=3 {st3['unseen']:.3f} ({st3['s9']}/{st3['s5']}/{st3['n']}) | {ms(u9_3)}   ||   "
                f"K=4/18 {np.mean(u):.3f} ({len(u9)}/{s5}/{len(rs)}) | {ms(u9)} | rest {np.mean(rest):.3f}")
    return res


# ---------------------------------------------------------------- C1-C3
def c1():
    out("\n" + "=" * 100)
    out("C1. RQ2 structure per d: K = 2, n in {3,4,5,7} pooled, seeds 1-20, succeeded (seen >= .9) runs only")
    out("    cell: mean ± SD (ddof 1) | runs (n=3/4/5/7)")
    res = {}
    for d in (1, 2, 3):
        for sn in ORDER:
            rs = [(n, s, load(path(sn, n, d, s))) for n in NS for s in range(1, 21)]
            ok = [(n, s, r) for n, s, r in rs if r and r["seen"]["both"] >= .9]
            e = {"runs": len(ok), "by_n": {n: sum(x[0] == n for x in ok) for n in NS},
                 "per_run": [dict(n=n, seed=s, unseen=r["unseen"]["both"], **{m: f(r) for m, f in METRICS}) for n, s, r in ok]}
            for m, f in METRICS:
                e[m] = [f(r) for _, _, r in ok]
            res[f"d{d}_{sn}"] = e
            out(f"  d={d} {JA[sn]:>6s}: runs {len(ok):2d} ({'/'.join(str(e['by_n'][n]) for n in NS)}) | "
                + " | ".join(f"{m} {ms(e[m])}" for m, _ in METRICS))
            if 0 < len(ok) < 5:
                for p in e["per_run"]:
                    out(f"        n={p['n']} seed={p['seed']}: unseen {p['unseen']:.3f} topsim {p['topsim']:.3f} "
                        f"probe {p['probe_unseen_goal']:.3f} inter {p['interaction_share']:.3f}")
    return res


def c2():
    out("\n" + "=" * 100)
    out("C2. RQ3 structure per K and d: n = 3, held-out sum = 0, seeds 1-20, succeeded (seen >= .9) runs only")
    out("    probe = mean over attributes of the per-attribute probe's unseen accuracy (chance 1/3); interaction share")
    out("    = residual SS / total SS of an additive fit sum_j a_j[x_j] + c to the centred per-position logits on seen tasks")
    res = {}
    for d in (1, 2, 3):
        for K in (2, 3, 4):
            for sn in RQ3S:
                rows = []
                for s in range(1, 21):
                    p = path3(sn, K, d, s)
                    r = load(p)
                    if r is None or r["seen"]["both"] < .9:
                        continue
                    if "interaction_share" in r:
                        inter = float(np.mean(r["interaction_share"]))
                    else:  # original K >= 3 runs: from the saved model of the same-seed re-run
                        snd = load_sender(p.replace(R, MODELS, 1)[:-5] + ".pt")
                        inter = interaction_share(snd, [tuple(t) for t in r["train_tasks"]], 3, steps_of(r))
                    rows.append(dict(seed=s, unseen=r["unseen"]["both"], topsim=float(r["topsim"]),
                                     probe=float(np.mean([v["unseen"] for v in r["probe"].values()])),
                                     probe_attr={k: v["unseen"] for k, v in r["probe"].items()}, inter=inter))
                res[f"d{d}_K{K}_{sn}"] = rows
                out(f"  d={d} K={K} {JA[sn]:>4s}: runs {len(rows):2d} | topsim {ms([x['topsim'] for x in rows])} | "
                    f"probe {ms([x['probe'] for x in rows])} | inter {ms([x['inter'] for x in rows])}")
                if 0 < len(rows) < 5:
                    for x in rows:
                        out(f"        seed={x['seed']}: unseen {x['unseen']:.3f} topsim {x['topsim']:.3f} "
                            f"probe {x['probe']:.3f} inter {x['inter']:.3f}")
    return res


def c3():
    out("\n" + "=" * 100)
    out("C3. learned orthogonal A, K = 2, n = 4, 5, d = 1-3, succeeded runs (seq_count seeds 1-10, linctl_prereg 11-20)")
    out("    eigen-angles |theta_j| of A (all 64), and weighted by where the task codes h_0 = W x live")
    res = {}
    for n in (4, 5):
        for d in (1, 2, 3):
            angs, wts, per = [], [], []
            for s in range(1, 21):
                p = path("orth", n, d, s)
                r = load(p)
                if r is None or r["seen"]["both"] < .9:
                    continue
                snd = load_sender(p.replace(R, MODELS, 1)[:-5] + ".pt")
                with torch.no_grad():
                    A = snd.A.weight.numpy().astype(np.float64)
                    tasks = [(i, g) for i in range(n) for g in range(n)]
                    H0 = snd.embed(onehot_tasks(tasks, n)[0]).numpy().astype(np.float64)  # (tasks, hidden)
                assert np.abs(A.T @ A - np.eye(len(A))).max() < 1e-4
                lam, V = np.linalg.eig(A)
                th = np.abs(np.angle(lam))
                coef = np.linalg.solve(V, H0.T)  # h_0 in the eigenbasis (A normal -> V unitary)
                w = (np.abs(coef) ** 2).sum(1)
                w = w / w.sum()
                angs.append(th)
                wts.append(w)
                order = np.argsort(th)
                cw = np.cumsum(w[order])
                per.append(dict(seed=s, median_all=float(np.median(th)), wmedian=float(th[order][np.searchsorted(cw, .5)]),
                                top_angles=[float(x) for x in th[np.argsort(-w)][:6]],
                                top_weights=[float(x) for x in np.sort(w)[::-1][:6]]))
            if not per:
                continue
            th, w = np.concatenate(angs), np.concatenate(wts) / len(wts)
            o = np.argsort(th)
            cw = np.cumsum(w[o])
            q = lambda p: float(th[o][np.searchsorted(cw, p)])
            e = dict(runs=len(per), all_median=float(np.median(th)), all_range=[float(th.min()), float(th.max())],
                     w_median=q(.5), w_q10=q(.1), w_q90=q(.9), per_run=per)
            res[f"n{n}_d{d}"] = e
            out(f"  n={n} d={d}: runs {len(per):2d} | all 64 eigen-angles: median {e['all_median']:.3f} rad "
                f"(range {e['all_range'][0]:.3f}-{e['all_range'][1]:.3f}) | weighted by task codes: median "
                f"{e['w_median']:.3f} (10-90% {e['w_q10']:.3f}-{e['w_q90']:.3f}) rad; per-run weighted medians "
                + ", ".join(f"{p['wmedian']:.2f}" for p in per))
    return res


def main():
    global R, MODELS, OUT
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=R)
    p.add_argument("--models", default=None)
    p.add_argument("--out", default=OUT)
    a = p.parse_args()
    R, MODELS, OUT = a.root.rstrip("/"), (a.models or a.root).rstrip("/"), a.out
    os.makedirs(OUT, exist_ok=True)
    data = {"figures": figures(), "phase": phase(), "t1": table_d1(), "t2": table_structure(), "t5": table_linctl(),
            "t6": table_opt(), "a1": a1(), "a2": a2(), "a3": a3(), "b": b_tables(), "c1": c1(), "c2": c2(), "c3": c3()}
    json.dump(data, open(f"{OUT}/data.json", "w"), indent=1, default=str)
    open(f"{OUT}/result.txt", "w").write("\n".join(lines) + "\n")
    print(f"wrote {OUT}/result.txt, data.json")


if __name__ == "__main__":
    main()
