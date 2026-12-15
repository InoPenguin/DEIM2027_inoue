import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy.stats as st
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

import tankyu.figs.lib.analysis as an
import tankyu.figs.lib.d0 as a0
from tankyu.figs.lib.analysis import BSTYLE, LVCOL, load, load_sender, maj
from tankyu.toy.grids import COVLEVEL, cov_cond

NEW, OUT = "results/toy", None
ORDER = ("gru", "gru1", "linear", "spec", "orth")
GN = {"gru": "gru", "gru1": "gru1", "linear": "lin_nofb", "spec": "spec_nofb", "orth": "orth_nofb"}
NS = (4, 5, 6, 7)
N75 = COVLEVEL[75]
S20, S10 = range(1, 51), range(1, 11)
LABEL = dict(an.LABEL, gru1="GRU (input once)")
COLOR = dict(an.COLOR, gru1="#7a7a7a")
MARKER = dict(an.MARKER, gru1="v")
LS = {"gru1": (0, (3, 2))}
EN = {2: "Sender tuple", 3: "Receiver tuple", 4: "both sequential"}
ECOL = {4: "#666666", 2: "#1baf7a", 3: "#d98c00"}
EMK = {4: "o", 2: "s", 3: "D"}
CHANCE = float(np.mean([1 / n ** 2 for n in NS]))
CM = 1 / 2.54
RC = {"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "xtick.labelsize": 9, "ytick.labelsize": 9,
      "legend.fontsize": 9, "pdf.fonttype": 42, "ps.fonttype": 42, "font.family": "DejaVu Sans"}
LOG = []


# ログに出力（values.txt に残す）
def out(s=""):
    print(s)
    LOG.append(s)


# グリッド・条件・ゲームの d・シードから結果ファイルの場所
def pn(grid, cond, gd, seeds=S20):
    return {s: f"{NEW}/{grid}/{cond}/delay{gd}_seed{s}.json" for s in seeds}


# ゲームの d ごとのシード
def seeds_of(gd):
    return S20 if gd <= 4 else S10


# 網羅率 75% の条件名
def c75(n, sn):
    return cov_cond(n, N75[n], GN[sn])


# 両者逐次・網羅率 75% の結果ファイル
def std(sn, n, gd, seeds=None, reward="all"):
    if reward == "partial":
        g = "c75_part_d14" if gd <= 4 else "c75_part_d58"
    else:
        g = "c75_seq_d13" if gd <= 3 else ("c75_seq_d4" if gd == 4 else "c75_seq_d58")
    return pn(g, c75(n, sn), gd, seeds or seeds_of(gd))


# 行動空間の条件（2：Sender がタプル、3：Receiver がタプル、4：両者逐次）の結果ファイル
def cond(e, sn, n, gd, reset=False):
    rr = "rr_" if reset else ""
    if e == 4:
        return pn("c75_rr_seq", rr + c75(n, sn), gd) if reset else std(sn, n, gd)
    if e == 2:
        return pn(f"c75_{rr}stup", rr + cov_cond(n, N75[n], "grut" if sn == "gru" else GN[sn]), gd)
    return pn(f"c75_{rr}rtup", rr + c75(n, sn), gd)


# 結果ファイルを読む（無いものは除く）
def runs(paths):
    return {s: r for s, r in ((s, load(p)) for s, p in paths.items()) if r is not None}


# n = 4–7 をまとめて読む
def pooled(fn):
    return {(n, s): r for n in NS for s, r in runs(fn(n)).items()}


# 指標の値を配列にする
def vals(rs, key):
    return np.array([r[key]["both"] for r in rs.values()])


# 平均と 95% 信頼区間の半幅（t 分布）
def ci(v):
    v = np.asarray(v, float)
    if len(v) < 2:
        return (v.mean() if len(v) else np.nan), 0.0
    return v.mean(), st.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))


# 図を PNG と PDF で保存
def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(f"{OUT}/{name}.{ext}", dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    out(f"  -> {name}.png / .pdf")


# 折れ線グラフの軸の体裁
def style_ax(ax):
    ax.set_ylim(-0.04, 1.04)
    ax.set_yticks([0, 0.5, 1])
    ax.grid(alpha=0.3)


# 棒グラフの軸の体裁
def bar_ax(ax):
    ax.set_ylim(0, 1.04)
    ax.set_yticks([0, 0.5, 1])
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)


# Sender の凡例
def sender_handles(senders=ORDER):
    return [Line2D([], [], color=COLOR[s], marker=MARKER[s], ms=4, lw=1.4, ls=LS.get(s, "-"), label=LABEL[s])
            for s in senders]


# 棒グラフの色と線種
def bar_kw(sn, filled=True):
    if filled:
        return dict(color=COLOR[sn], alpha=0.5 if sn == "gru1" else 1.0, edgecolor=COLOR[sn],
                    ls="--" if sn == "gru1" else "-", lw=0.8)
    return dict(facecolor="white", edgecolor=COLOR[sn], hatch="////", lw=0.8, ls="--" if sn == "gru1" else "-")


# 棒グラフの凡例
def bar_handles():
    return [Patch(label=LABEL[s], **bar_kw(s)) for s in ORDER]


# 凡例を図の下に置く
def legend_below(fig, handles, ncol, bottom):
    fig.tight_layout(rect=(0, bottom, 1, 1))
    fig.legend(handles=handles, loc="lower center", ncol=ncol, frameon=False, bbox_to_anchor=(0.5, 0.0),
               handlelength=2.0, columnspacing=1.0)


# 試行数の範囲の表示
def counts(rs_by):
    c = [len(x) for x in rs_by]
    return f"{min(c)}" if min(c) == max(c) else f"{min(c)}-{max(c)}"


# RQ1 行動空間 × 遅延（GRU Sender）
def rq1_action_space_delay():
    out("\n" + "=" * 100)
    out("rq1_action_space_delay: GRU Sender (as the 11/20 slide fig_mix_delay), columns n = 4-7, x = new d 0-3 "
        "(game d 1-4), seeds 1-20; mean ± 95% t interval")
    xs = [0, 1, 2, 3]
    with plt.rc_context(RC):
        fig, axes = plt.subplots(2, 4, figsize=(17 * CM, 17 * CM * 0.50), sharex=True, sharey=True)
        for j, n in enumerate(NS):
            for e in (4, 2, 3):
                D = {nd: runs(cond(e, "gru", n, nd + 1)) for nd in xs}
                out(f"  n={n} {EN[e]:16s} " + " ".join(f"d{nd}: {vals(D[nd], 'seen').mean():.3f}/"
                                                        f"{vals(D[nd], 'unseen').mean():.3f} ({len(D[nd])})" for nd in xs))
                for i, key in enumerate(("seen", "unseen")):
                    mh = [ci(vals(D[nd], key)) for nd in xs]
                    axes[i, j].errorbar(xs, [m for m, _ in mh], [h for _, h in mh], color=ECOL[e], marker=EMK[e], ms=4,
                                        lw=1.4, capsize=2, label=EN[e])
            axes[0, j].set_title(f"n = {n}")
            axes[1, j].set_xlabel("delay d")
            for i in (0, 1):
                style_ax(axes[i, j])
                axes[i, j].set_xticks(xs)
        axes[0, 0].set_ylabel("Seen accuracy")
        axes[1, 0].set_ylabel("Unseen accuracy")
        h, _ = axes[0, 0].get_legend_handles_labels()
        legend_below(fig, h, 3, 0.08)
        save(fig, "rq1_action_space_delay")


# RQ1 行動空間 × 遅延（Sender ごと）
def rq1_action_space_delay_by_sender():
    out("\n" + "=" * 100)
    out("rq1_action_space_delay_by_sender (extra): columns = five Senders, n = 4-7 pooled (80 runs per point), "
        "x = new d 0-3, mean ± 95% t")
    xs = [0, 1, 2, 3]
    with plt.rc_context(RC):
        fig, axes = plt.subplots(2, 5, figsize=(17 * CM, 17 * CM * 0.46), sharex=True, sharey=True)
        for j, sn in enumerate(ORDER):
            for e in (4, 2, 3):
                D = {nd: pooled(lambda n: cond(e, sn, n, nd + 1)) for nd in xs}
                out(f"  {sn:6s} {EN[e]:16s} " + " ".join(f"d{nd}: {vals(D[nd], 'seen').mean():.3f}/"
                                                         f"{vals(D[nd], 'unseen').mean():.3f} ({len(D[nd])})" for nd in xs))
                for i, key in enumerate(("seen", "unseen")):
                    mh = [ci(vals(D[nd], key)) for nd in xs]
                    axes[i, j].errorbar(xs, [m for m, _ in mh], [h for _, h in mh], color=ECOL[e], marker=EMK[e], ms=3.5,
                                        lw=1.3, capsize=1.5, label=EN[e])
            axes[0, j].set_title(LABEL[sn] if sn != "spec" else "Non-expansive\nlinear")
            axes[1, j].set_xlabel("delay d")
            for i in (0, 1):
                style_ax(axes[i, j])
                axes[i, j].set_xticks(xs)
        axes[0, 0].set_ylabel("Seen accuracy")
        axes[1, 0].set_ylabel("Unseen accuracy")
        h, _ = axes[0, 0].get_legend_handles_labels()
        legend_below(fig, h, 3, 0.09)
        save(fig, "rq1_action_space_delay_by_sender")


# RQ1 行動空間の棒グラフ（d = 0）
def rq1_action_space_bar():
    out("\n" + "=" * 100)
    out("rq1_action_space_bar: new d = 0 (game d 1), n = 4-7 pooled, seeds 1-20 (80 runs per bar), mean ± 95% t; "
        f"dashed = chance (mean 1/n^2 = {CHANCE:.3f})")
    D = {e: {sn: pooled(lambda n: cond(e, sn, n, 1)) for sn in ORDER} for e in EN}
    with plt.rc_context(RC):
        fig, axes = plt.subplots(2, 1, figsize=(17 * CM, 17 * CM * 0.48), sharex=True)
        for i, key in enumerate(("seen", "unseen")):
            ax = axes[i]
            for x, e in enumerate(EN):
                cells = []
                for k, sn in enumerate(ORDER):
                    m, h = ci(vals(D[e][sn], key))
                    ax.bar(x + (k - 2) * 0.16, m, 0.16 * 0.92, yerr=h, capsize=1.5, error_kw=dict(lw=0.7), **bar_kw(sn))
                    cells.append(f"{sn} {m:.3f}±{h:.3f} ({len(D[e][sn])})")
                out(f"  {key:6s} {EN[e]:16s} " + " | ".join(cells))
            ax.axhline(CHANCE, color="black", ls="--", lw=0.8)
            bar_ax(ax)
        axes[0].set_ylabel("Seen accuracy")
        axes[1].set_ylabel("Unseen accuracy")
        axes[1].set_xticks(range(3), list(EN.values()))
        legend_below(fig, bar_handles(), 5, 0.07)
        save(fig, "rq1_action_space_bar")
    return D


# RQ1 Receiver reset の棒グラフ（d = 0）
def rq1_receiver_reset(D0):
    out("\n" + "=" * 100)
    out("rq1_receiver_reset: new d = 0 (game d 1), three conditions, Receiver + Adam re-initialised every 2,500 updates "
        "(3 times); n = 4-7 pooled, seeds 1-20 (80 runs per bar), mean ± 95% t; paired difference reset - no reset "
        "(same n and seed, so the same split)")
    R = {e: {sn: pooled(lambda n: cond(e, sn, n, 1, reset=True)) for sn in ORDER} for e in EN}
    w = 0.38
    with plt.rc_context(RC):
        fig, axes = plt.subplots(2, 3, figsize=(17 * CM, 17 * CM * 0.50), sharey=True)
        for j, e in enumerate(EN):
            for i, key in enumerate(("seen", "unseen")):
                ax = axes[i, j]
                for k, sn in enumerate(ORDER):
                    for rst, dx in ((False, -w / 2), (True, w / 2)):
                        m, h = ci(vals((R if rst else D0)[e][sn], key))
                        ax.bar(k + dx, m, w * 0.95, yerr=h, capsize=1.2, error_kw=dict(lw=0.6), **bar_kw(sn, rst))
                    a, b = D0[e][sn], R[e][sn]
                    ks = sorted(set(a) & set(b))
                    dm, dh = ci([b[q][key]["both"] - a[q][key]["both"] for q in ks])
                    out(f"  {key:6s} {EN[e]:16s} {sn:6s} no {vals(a, key).mean():.3f} ({len(a)}) reset "
                        f"{vals(b, key).mean():.3f} ({len(b)}) diff {dm:+.3f} [{dm - dh:+.3f}, {dm + dh:+.3f}] pairs {len(ks)}")
                ax.axhline(CHANCE, color="black", ls="--", lw=0.8)
                bar_ax(ax)
                ax.set_xticks([])
            axes[0, j].set_title(EN[e])
        axes[0, 0].set_ylabel("Seen accuracy")
        axes[1, 0].set_ylabel("Unseen accuracy")
        hs = bar_handles() + [Patch(facecolor="white", edgecolor="#444444", hatch="////", lw=0.8, label="no reset"),
                              Patch(color="#444444", label="with reset")]
        legend_below(fig, hs, 4, 0.12)
        save(fig, "rq1_receiver_reset")


# 相図のレベル（網羅率 75%、L4 = 未知 ≥ 0.5）
def level75(seen, unseen, n):
    right = int(round(seen * N75[n]))
    if right >= 2:
        return 4 if unseen >= .5 else 3
    return 1 if right == 0 else 2


# 相図の1パネル
def phase_panel(ax, grid, sn, fs):
    DS = range(8)
    L = np.array([[grid[(sn, n, d)][2] for d in DS] for n in NS])
    ax.imshow(L, cmap=LVCOL, vmin=.5, vmax=4.5, origin="lower", aspect="auto")
    for i, n in enumerate(NS):
        for j, d in enumerate(DS):
            se, un, _ = grid[(sn, n, d)]
            ax.text(j, i, f"{se:.2f}\n{un:.2f}".replace("0.", "."), ha="center", va="center", fontsize=fs,
                    linespacing=1.0, color="white" if L[i, j] == 4 else "#222222")
    a0.draw_boundaries(ax, L)
    ax.set_xticks(range(8), list(DS))
    ax.set_yticks(range(len(NS)), NS)
    ax.set_xlabel("delay d")
    ax.set_title(a0.TITLE[sn], fontsize=9, fontweight="bold")


# RQ1 相図
def rq1_phase():
    out("\n" + "=" * 100)
    out("rq1_phase: rows n = 4-7, columns new d = 0-7 (game d 1-8), seeds 1-10 in every cell (as f14); cell 'seen/unseen "
        "L' = level reached by >= half of the runs; C = number of training pairs (12 / 19 / 27 / 37)")
    grid = {}
    for sn in ORDER:
        for n in NS:
            for nd in range(8):
                rs = list(runs(std(sn, n, nd + 1, S10)).values())
                if len(rs) < 10:
                    grid[(sn, n, nd)] = None
                    continue
                se, un = [r["seen"]["both"] for r in rs], [r["unseen"]["both"] for r in rs]
                grid[(sn, n, nd)] = (float(np.mean(se)), float(np.mean(un)), maj([level75(a, b, n) for a, b in zip(se, un)]))
        out(f"  {sn}")
        for n in NS:
            out(f"    n={n}: " + "  ".join("---" if grid[(sn, n, d)] is None else
                                          f"{grid[(sn, n, d)][0]:.2f}/{grid[(sn, n, d)][1]:.2f} L{grid[(sn, n, d)][2]}"
                                          for d in range(8)))
    if any(v is None for v in grid.values()):
        out("  NOT drawn: runs missing")
        return
    legend = [Patch(color=LVCOL(X - 1), label=lab) for X, lab in
              ((1, "L1  seen < 1/C"), (2, "L2  seen = 1/C"), (3, "L3  seen > 1/C"), (4, "L4  L3 + unseen ≥ .5"))]
    legend += [Line2D([], [], color="#d62728", ls=BSTYLE[X], lw=2.0, label=lab) for X, lab in
               ((1, "L1 | L2"), (2, "L2 | L3"), (3, "L3 | L4"))]
    with plt.rc_context(RC):
        w = 17 * CM
        fig, axes = plt.subplots(1, 2, figsize=(w, w * 0.40), sharey=True)
        for ax, sn in zip(axes, ("gru", "orth")):
            phase_panel(ax, grid, sn, 9)
        axes[0].set_ylabel("recipe types n")
        fig.tight_layout(rect=(0, 0.13, 1, 1))
        fig.legend(handles=legend, loc="lower center", ncol=4, frameon=False, handlelength=1.8, columnspacing=1.0,
                   bbox_to_anchor=(.5, 0.0))
        save(fig, "rq1_phase_2")
        fig, axes = plt.subplots(2, 3, figsize=(w, w * 0.80))
        for k, sn in enumerate(ORDER):
            phase_panel(axes.flat[k], grid, sn, 7)
            if k % 3 == 0:
                axes.flat[k].set_ylabel("recipe types n")
        axes.flat[-1].axis("off")
        fig.tight_layout()
        axes.flat[-1].legend(handles=legend, loc="center", ncol=1, frameon=False, handlelength=1.8)
        save(fig, "rq1_phase_all")
        out("  (rq1_phase_all: cell numbers 7 pt so that 8 columns fit a third of 17 cm; everything else 9 pt)")


# RQ1 遅延と正解率の折れ線
def rq1_delay():
    out("\n" + "=" * 100)
    out("rq1_delay (fig_rq2_delay_nodots_gru1, new d): n = 4-7, new d = 0-2 (game d 1-3), seeds 1-20; "
        "cell = mean unseen (successes .9 / .5 / runs)")
    an.LABEL.update(LABEL); an.COLOR.update(COLOR); an.MARKER.update(MARKER); an.LINESTYLE.update(LS)
    P = {n: {sn: {nd: an.stats([{"unseen": r["unseen"]["both"], "seen": r["seen"]["both"]}
                                for r in runs(std(sn, n, nd + 1, S20)).values()]) for nd in (0, 1, 2)}
             for sn in ORDER} for n in NS}
    for n in NS:
        for nd in (0, 1, 2):
            out(f"   n={n} d={nd} | " + " | ".join(f"{s} {an.fmt(P[n][s][nd])}" for s in ORDER))
    an.OUT = OUT
    an.paper_fig([0, 1, 2], NS, lambda n, sn, d: P[n][sn][d], ORDER, "delay d", [f"n = {n}" for n in NS],
                 "rq1_delay", dots=False)


# RQ1 全か無か vs 部分報酬
def rq1_partial_reward():
    out("\n" + "=" * 100)
    out("rq1_partial_reward: both sequential, all-or-nothing vs partial reward (0.5 per right attribute), n = 4-7, "
        "new d = 0-7 (game d 1-8); new d 0-3 seeds 1-20, 4-7 seeds 1-10; mean ± SE")
    xs = list(range(8))
    with plt.rc_context(RC):
        fig, axes = plt.subplots(2, 8, figsize=(17 * CM, 17 * CM * 0.54), sharex=True, sharey=True)
        for h, rew in enumerate(("all", "partial")):
            for j, n in enumerate(NS):
                c = h * 4 + j
                for k, sn in enumerate(ORDER):
                    D = {nd: runs(std(sn, n, nd + 1, reward=rew)) for nd in xs}
                    out(f"  {rew:7s} n={n} {sn:6s} " + " ".join(f"d{nd}:{vals(D[nd], 'seen').mean():.2f}/"
                                                                f"{vals(D[nd], 'unseen').mean():.2f}({len(D[nd])})"
                                                                for nd in xs))
                    off = (k - 2) * 0.08
                    for i, key in enumerate(("seen", "unseen")):
                        v = [vals(D[nd], key) for nd in xs]
                        axes[i, c].errorbar(np.array(xs) + off, [x.mean() for x in v],
                                            [x.std(ddof=1) / np.sqrt(len(x)) for x in v], color=COLOR[sn],
                                            marker=MARKER[sn], ms=2.5, lw=1.0, ls=LS.get(sn, "-"), elinewidth=0.6)
                axes[0, c].set_title(f"n = {n}")
                axes[1, c].set_xlabel("delay d")
                for i in (0, 1):
                    style_ax(axes[i, c])
                    axes[i, c].set_xticks([0, 2, 4, 6])
                    axes[i, c].set_xlim(-0.5, 7.5)
            for i in (0, 1):
                axes[i, 4].spines["left"].set_linewidth(2.0)
        axes[0, 0].set_ylabel("Seen accuracy")
        axes[1, 0].set_ylabel("Unseen accuracy")
        fig.tight_layout(rect=(0, 0.08, 1, 0.95), w_pad=0.3, h_pad=0.8)
        x0, x1 = axes[0, 0].get_position().x0, axes[0, 3].get_position().x1
        fig.text((x0 + x1) / 2, 0.97, "all-or-nothing reward", ha="center", va="bottom", fontweight="bold")
        x0, x1 = axes[0, 4].get_position().x0, axes[0, 7].get_position().x1
        fig.text((x0 + x1) / 2, 0.97, "partial reward", ha="center", va="bottom", fontweight="bold")
        fig.legend(handles=sender_handles(), loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 0.0),
                   handlelength=2.2, columnspacing=1.0)
        save(fig, "rq1_partial_reward")


# 学習 12 通り固定で n を変える条件の結果ファイル
def n12_src(n, sn, gd):
    return pn("cov_n", f"covmp_n{n}k2N12_{GN[sn]}", gd)


# K を変える条件の結果ファイル
def k_src(K, N, sn, gd):
    if K == 2:
        return n12_src(4, sn, gd) if N == 12 else std(sn, 4, gd, S20)
    if N == 12:
        return pn("cov_k", f"covmp_n4k{K}N12_{GN[sn]}", gd)
    return pn("c75_k_d2" if gd == 2 else "e3_cov", f"covmp_n4k{K}N{N}_{GN[sn]}", gd)


# RQ2 の折れ線（列 = d）
def rq2_lines(axes, xs, src_of, chance, xl, xlabel, tag, nds=(0, 1, 2)):
    for j, nd in enumerate(nds):
        for k, sn in enumerate(ORDER):
            D = [runs(src_of(x, sn, nd + 1)) for x in xs]
            out(f"  {tag} d={nd} {sn:6s} " + " | ".join(f"{x}: {vals(r, 'seen').mean():.3f}/{vals(r, 'unseen').mean():.3f}"
                                                   f" ({len(r)})" for x, r in zip(xs, D)))
            off = (k - 2) * 0.05
            for i, key in enumerate(("seen", "unseen")):
                mh = [ci(vals(r, key)) for r in D]
                axes[i, j].errorbar(np.arange(len(xs)) + off, [m for m, _ in mh], [h for _, h in mh], color=COLOR[sn],
                                    marker=MARKER[sn], ms=3.5, lw=1.3, ls=LS.get(sn, "-"), capsize=1.5, elinewidth=0.7)
        axes[0, j].set_title(f"d = {nd}")
        axes[1, j].set_xlabel(xlabel)
        for i in (0, 1):
            ax = axes[i, j]
            ax.step(range(len(xs)), chance, where="mid", color="black", ls="--", lw=0.7)
            style_ax(ax)
            ax.set_xticks(range(len(xs)), xl)
            ax.set_xlim(-0.4, len(xs) - 0.6)


# RQ2 の図を組み立てる
def rq2_fig(name, halves):
    comb = len(halves) > 1
    with plt.rc_context(RC):
        fig, axes = plt.subplots(2, 3 * len(halves), figsize=(17 * CM, 17 * CM * 0.50), sharey=True)
        for h, (title, xs, src_of, chance, xl, xlabel, clabel) in enumerate(halves):
            rq2_lines(axes[:, 3 * h:3 * h + 3], xs, src_of, chance, [str(x) for x in xs] if comb else xl,
                      "" if comb else xlabel, f"{name}[{title or ''}]")
            if h:
                for i in (0, 1):
                    axes[i, 3 * h].spines["left"].set_linewidth(2.0)
        axes[0, 0].set_ylabel("Seen accuracy")
        axes[1, 0].set_ylabel("Unseen accuracy")
        fig.tight_layout(rect=(0, 0.14 if comb else 0.08, 1, 0.95 if comb else 1), w_pad=0.4)
        for h, (title, *_, clabel) in enumerate(halves):
            if title:
                x0, x1 = axes[0, 3 * h].get_position().x0, axes[0, 3 * h + 2].get_position().x1
                fig.text((x0 + x1) / 2, 0.97, title, ha="center", va="bottom", fontweight="bold")
                fig.text((x0 + x1) / 2, 0.135, clabel, ha="center", va="top")
        fig.legend(handles=sender_handles(), loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 0.0),
                   handlelength=2.2, columnspacing=1.0)
        save(fig, name)


# RQ2 の図（n と K）
def rq2():
    out("\n" + "=" * 100)
    out("RQ2: columns new d = 0, 1, 2 (game d 1-3), seeds 1-20, mean ± 95% t; dashed = chance 1/n^K. "
        "cell = seen/unseen mean (runs)")
    fixed_n = (NS, n12_src, [1 / n ** 2 for n in NS], [f"{n}\n({12 / n ** 2:.0%})" for n in NS], "values n (coverage)",
               "values n (coverage " + ", ".join(f"{12 / n ** 2:.0%}" for n in NS) + ")")
    cov_n = (NS, lambda n, sn, gd: std(sn, n, gd, S20), [1 / n ** 2 for n in NS], [f"{n}\n({N75[n]})" for n in NS],
             "values n (training pairs)", "values n (training pairs " + ", ".join(str(N75[n]) for n in NS) + ")")
    Ks = (2, 3, 4)
    fixed_k = (Ks, lambda K, sn, gd: k_src(K, 12, sn, gd), [4.0 ** -K for K in Ks],
               [f"{K}\n({12 / 4 ** K:.0%})" for K in Ks], "attributes K (coverage)",
               "attributes K (coverage " + ", ".join(f"{12 / 4 ** K:.0%}" for K in Ks) + ")")
    KN = {2: 12, 3: 48, 4: 192}
    cov_k = (Ks, lambda K, sn, gd: k_src(K, KN[K], sn, gd), [4.0 ** -K for K in Ks], [f"{K}\n({KN[K]})" for K in Ks],
             "attributes K (training items)", "attributes K (training items " + ", ".join(str(KN[K]) for K in Ks) + ")")
    rq2_fig("rq2_fixed_n_train", [(None,) + fixed_n])
    rq2_fig("rq2_fixed_coverage_n", [(None,) + cov_n])
    rq2_fig("rq2_fixed_k_train", [(None,) + fixed_k])
    rq2_fig("rq2_fixed_coverage_k", [(None,) + cov_k])
    rq2_fig("rq2_n_combined", [("12 training pairs",) + fixed_n, ("coverage 75%",) + cov_n])
    rq2_fig("rq2_k_combined", [("12 training items",) + fixed_k, ("coverage 75%",) + cov_k])


GEO_S = ("linear", "spec", "orth")


# RQ3 幾何の試行ごとの値（保存したモデルから計算し、json にも保存）
def geometry_runs():
    from tankyu.figs.lib.geometry import RANDOM_COS, geometry
    R, miss = [], []
    for sn in GEO_S:
        for n in (4, 5):
            for nd in (0, 1, 2):
                for s, p in std(sn, n, nd + 1, S20).items():
                    r = load(p)
                    if r is None or r["seen"]["both"] < 0.9:
                        continue
                    if not os.path.exists(p[:-5] + ".pt"):
                        miss.append(p)
                        continue
                    g = geometry(load_sender(p[:-5] + ".pt"), n, 2 * (nd + 1))
                    R.append(dict(sender=sn, n=n, nd=nd, seed=s, unseen=r["unseen"]["both"], **g))
    return R, miss, RANDOM_COS


# RQ3 幾何の1パネル（角度と大きさ）
def geo_panel(axc, axn, R, nd, rcos):
    ts = None
    for sn in GEO_S:
        rs = [r for r in R if r["sender"] == sn and r["nd"] == nd]
        if not rs:
            out(f"  d={nd} {sn:6s} runs 0")
            continue
        cos = np.array([r["cos"] for r in rs])
        nrm = np.array([(np.array(r["norm_ing"]) + np.array(r["norm_goal"])) / 2 for r in rs])
        ts = np.arange(cos.shape[1])
        m, sd = cos.mean(0), cos.std(0, ddof=1) if len(rs) > 1 else np.zeros(len(ts))
        axc.fill_between(ts, np.clip(m - sd, 0, None), m + sd, color=COLOR[sn], alpha=0.18, lw=0)
        axc.plot(ts, m, color=COLOR[sn], marker=MARKER[sn], ms=3.5, lw=1.3)
        lg = np.log10(nrm)
        gm, gs = lg.mean(0), lg.std(0, ddof=1) if len(rs) > 1 else np.zeros(len(ts))
        axn.fill_between(ts, 10 ** (gm - gs), 10 ** (gm + gs), color=COLOR[sn], alpha=0.18, lw=0)
        axn.plot(ts, 10 ** gm, color=COLOR[sn], marker=MARKER[sn], ms=3.5, lw=1.3)
        out(f"  d={nd} {sn:6s} runs {len(rs):2d} (n=4/5: {sum(r['n'] == 4 for r in rs)}/{sum(r['n'] == 5 for r in rs)}, "
            f"seeds {sorted({r['seed'] for r in rs})}) |cos| " + " ".join(f"{v:.3f}" for v in m)
            + " | norm (geometric mean) " + " ".join(f"{v:.2f}" for v in 10 ** gm))
    for ax in (axc, axn):
        if ts is not None:
            ax.set_xticks(ts)
        ax.set_xlabel("time step t")
        ax.grid(alpha=0.3)
    axn.set_yscale("log")
    axc.axhline(rcos, color="#444444", ls=":", lw=0.9)
    axc.set_ylim(0, 0.8)


# RQ3 幾何の図
def rq3_geometry():
    out("\n" + "=" * 100)
    out("rq3_geometry: succeeded runs (seen >= .9), n = 4, 5 pooled, seeds 1-20, saved models of the c75 runs. Left: "
        "mean over (ingredient pair, goal pair) of |cos| of the two difference vectors after t steps (band ± 1 SD over "
        "runs; dotted = E|cos| of random directions in 64-d). Right: (mean norm of the ingredient differences + mean "
        "norm of the goal differences) / 2, geometric mean over runs (band ± 1 SD of log10)")
    R, miss, rcos = geometry_runs()
    out(f"  runs with a model {len(R)}; succeeded runs without a model {len(miss)}")
    json.dump(R, open(f"{OUT}/rq3_geometry_runs.json", "w"))
    with plt.rc_context(RC):
        fig, (a, b) = plt.subplots(1, 2, figsize=(8 * CM, 8 * CM * 0.66))
        geo_panel(a, b, R, 2, rcos)
        a.set_ylabel("|cos|")
        b.set_ylabel("norm")
        a.set_title("angle")
        b.set_title("magnitude")
        fig.tight_layout(rect=(0, 0.14, 1, 1), w_pad=0.6)
        fig.legend(handles=sender_handles(GEO_S), loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.0),
                   handlelength=1.5, columnspacing=0.6, fontsize=8)
        save(fig, "rq3_geometry")
        out("  (rq3_geometry: legend 8 pt to fit 8 cm; everything else 9 pt)")
        fig, axes = plt.subplots(2, 3, figsize=(17 * CM, 17 * CM * 0.52), sharey="row")
        for j, nd in enumerate((0, 1, 2)):
            geo_panel(axes[0, j], axes[1, j], R, nd, rcos)
            axes[0, j].set_title(f"d = {nd}")
            axes[0, j].set_xlabel("")
        axes[0, 0].set_ylabel("|cos|")
        axes[1, 0].set_ylabel("norm")
        legend_below(fig, sender_handles(GEO_S), 3, 0.07)
        save(fig, "rq3_geometry_all_d")


# 位置プローブの値（未知の組み合わせ）
def probe_of(r, attr):
    p = r["probe"][-1] if isinstance(r["probe"], list) else r["probe"]
    return float(p[attr]["unseen"])


# 交互作用率の値
def inter_of(r):
    return float(np.mean(r["interaction_share"]))


# topsim の値
def topsim_of(r):
    return float(np.mean(r["topsim"]))


# RQ3 位置プローブと交互作用率（行動空間別）
def rq3_probe_action_space(D0):
    out("\n" + "=" * 100)
    out("rq3_probe_action_space: new d = 0, three conditions, succeeded runs (seen >= .9), n = 4-7 pooled, seeds 1-20; "
        "bar = mean, error = ± 1 SD over runs")
    mets = (("Ingredient\nprobe (unseen)", lambda r: probe_of(r, "ing")),
            ("Goal\nprobe (unseen)", lambda r: probe_of(r, "goal")),
            ("Interaction\nshare", inter_of))
    with plt.rc_context(RC):
        fig, axes = plt.subplots(3, 1, figsize=(17 * CM, 17 * CM * 0.66), sharex=True)
        for i, (lab, f) in enumerate(mets):
            ax = axes[i]
            for x, e in enumerate(EN):
                for k, sn in enumerate(ORDER):
                    ok = [r for r in D0[e][sn].values() if r["seen"]["both"] >= .9]
                    v = np.array([f(r) for r in ok])
                    if len(v):
                        ax.bar(x + (k - 2) * 0.16, v.mean(), 0.16 * 0.92, yerr=v.std(ddof=1) if len(v) > 1 else 0,
                               capsize=1.5, error_kw=dict(lw=0.7), **bar_kw(sn))
                    if i == 0:
                        out(f"  {EN[e]:16s} {sn:6s} succeeded {len(ok):2d}/{len(D0[e][sn])} | "
                            + " | ".join(f"{l.replace(chr(10), chr(32))} {a0.ms([g(r) for r in ok])}" for l, g in mets))
            ax.set_ylabel(lab)
            bar_ax(ax)
            ax.set_ylim(0, 1.12)
        axes[-1].set_xticks(range(3), list(EN.values()))
        legend_below(fig, bar_handles(), 5, 0.06)
        save(fig, "rq3_probe_action_space")


JA = {"gru": "GRU", "gru1": "GRU（入力1回）", "linear": "線形", "spec": "非拡大線形", "orth": "直交"}


# 平均 ± SD の表示
def mssd(v):
    v = np.asarray(v, float)
    if len(v) == 0:
        return "—"
    return f"{v.mean():.3f} ± {v.std(ddof=1):.3f}" if len(v) > 1 else f"{v.mean():.3f}（1試行）"


# 構造の指標の表の1行
def struct_row(ok):
    return (f"{mssd([topsim_of(r) for r in ok])} | {mssd([probe_of(r, 'ing') for r in ok])} | "
            f"{mssd([probe_of(r, 'goal') for r in ok])} | {mssd([inter_of(r) for r in ok])}")


# 表の数値（tables.md）
def tables(D0):
    T = ["# 表の数値（網羅率 75%、新しい d の定義、2026-11-28）", "",
         "新しい d = これまでの d − 1。K=2、n=4,5,6,7、学習に使う組み合わせ 12 / 19 / 27 / 37 通り（網羅率 75%、B.3 と同じ選び方、"
         "シードごと）。成功 = 既知の正解率 ≥ 0.9。未知 = 訓練にない組み合わせで両属性とも正解した割合（greedy）。SD は ddof=1。"
         "作成：`tankyu/figs/base.py`。", ""]
    T += ["## 表2：新しい d=0 における既知・未知の正解率", "",
          "両者逐次、シード 1–20（各セル20試行）。平均 ± SD。", "",
          "| n | Sender | 既知 | 未知 | 成功 / 試行 |", "|---|---|---|---|---|"]
    for n in NS:
        for sn in ORDER:
            rs = runs(std(sn, n, 1, S20))
            se, un = vals(rs, "seen"), vals(rs, "unseen")
            T.append(f"| {n} | {JA[sn]} | {mssd(se)} | {mssd(un)} | {int((se >= .9).sum())} / {len(rs)} |")
    T += ["", "## 表3：新しい d=0 における成功試行の記号列の構造", "",
          "両者逐次、n=4–7 をまとめて、シード 1–20 の成功試行。位置プローブは未知の組み合わせでの正解率（素材・ゴールそれぞれ、"
          "偶然 1/n）。交互作用率 = 加法モデルで説明できない分散の割合。平均 ± SD。", "",
          "| Sender | 成功試行（n=4/5/6/7） | topsim | 位置プローブ 素材 | 位置プローブ ゴール | 交互作用率 |",
          "|---|---|---|---|---|---|"]
    for sn in ORDER:
        ok = [(n, r) for n in NS for r in runs(std(sn, n, 1, S20)).values() if r["seen"]["both"] >= .9]
        by = "/".join(str(sum(x[0] == n for x in ok)) for n in NS)
        T.append(f"| {JA[sn]} | {len(ok)}（{by}） | {struct_row([r for _, r in ok])} |")
    T += ["", "## 表4：最適化手法の比較（新しい d=0）", "",
          "両者逐次、シード 1–10（各10試行）。学習率はこれまでと同じ（事前に決めた規則で選んだもの）。入力1回 GRU は Adam と "
          "SGD だけ。", "",
          "| n | Sender | 最適化（学習率） | 成功 / 試行 | 成功試行の未知 | 未知（全試行の平均） |", "|---|---|---|---|---|---|"]
    OPTS = (("Adam (1e-3)", None), ("AdamW (1e-3)", "adamw"), ("RMSprop (3e-3)", "rmsprop"),
            ("SGD+momentum (0.1)", "sgdm"), ("SGD (1)", "sgd"))
    agg = {}
    for n in NS:
        for sn in ("gru", "gru1", "linear", "spec", "orth"):
            for lab, o in OPTS:
                if sn == "gru1" and o not in (None, "sgd"):
                    continue
                src = std(sn, n, 1, S10) if o is None else pn(f"c75_opt_{o}", c75(n, sn), 1, S10)
                rs = runs(src)
                se, un = vals(rs, "seen"), vals(rs, "unseen")
                agg.setdefault((sn, lab), []).extend(zip(se, un))
                T.append(f"| {n} | {JA[sn]} | {lab} | {int((se >= .9).sum())} / {len(rs)} | {mssd(un[se >= .9])} | "
                         f"{un.mean() if len(un) else float('nan'):.3f} |")
    T += ["", "n=4–7 をまとめると：", "", "| Sender | 最適化（学習率） | 成功 / 試行 | 成功試行の未知 | 未知（全試行の平均） |",
          "|---|---|---|---|---|"]
    for (sn, lab), v in agg.items():
        se, un = np.array([a for a, _ in v]), np.array([b for _, b in v])
        T.append(f"| {JA[sn]} | {lab} | {int((se >= .9).sum())} / {len(v)} | {mssd(un[se >= .9])} | {un.mean():.3f} |")
    T += ["", "## 表5：遷移行列の制約の比較（新しい d=0〜2、n=4–7 の12条件、シード 1–20）", "",
          "両者逐次、各条件20試行。未知は全試行の平均 ± SD。", "",
          "| Sender | 新しい d | 成功 / 試行 | 未知（全試行） | 成功試行の未知 |", "|---|---|---|---|---|"]
    for sn in ORDER:
        for nd in (0, 1, 2, "all"):
            nds = (0, 1, 2) if nd == "all" else (nd,)
            rs = [r for n in NS for x in nds for r in runs(std(sn, n, x + 1, S20)).values()]
            se = np.array([r["seen"]["both"] for r in rs])
            un = np.array([r["unseen"]["both"] for r in rs])
            T.append(f"| {JA[sn]} | {'0–2 まとめ' if nd == 'all' else nd} | {int((se >= .9).sum())} / {len(rs)} | "
                     f"{mssd(un)} | {mssd(un[se >= .9])} |")
    T += ["", "## 記号列の構造を新しい d ごとに（11/15 の C1 の新しい定義版）", "",
          "両者逐次、n=4–7 をまとめて、シード 1–20 の成功試行。平均 ± SD。", "",
          "| 新しい d | Sender | 成功試行（n=4/5/6/7） | topsim | 位置プローブ 素材 | 位置プローブ ゴール | 交互作用率 |",
          "|---|---|---|---|---|---|---|"]
    for nd in (0, 1, 2):
        for sn in ORDER:
            ok = [(n, r) for n in NS for r in runs(std(sn, n, nd + 1, S20)).values() if r["seen"]["both"] >= .9]
            by = "/".join(str(sum(x[0] == n for x in ok)) for n in NS)
            T.append(f"| {nd} | {JA[sn]} | {len(ok)}（{by}） | {struct_row([r for _, r in ok])} |")
    T += ["", "## 参考：行動空間の3条件ごとの記号列の構造（rq3_probe_action_space の数値）", "",
          "新しい d=0、n=4–7 をまとめて、シード 1–20 の成功試行。平均 ± SD。", "",
          "| 条件 | Sender | 成功試行 | topsim | 位置プローブ 素材 | 位置プローブ ゴール | 交互作用率 |",
          "|---|---|---|---|---|---|---|"]
    for e in EN:
        for sn in ORDER:
            ok = [r for r in D0[e][sn].values() if r["seen"]["both"] >= .9]
            T.append(f"| {EN[e]} | {JA[sn]} | {len(ok)} / {len(D0[e][sn])} | {struct_row(ok)} |")
    open(f"{OUT}/tables.md", "w").write("\n".join(T) + "\n")
    out("  -> tables.md")


# 入口（--only で描く図を選ぶ）
def main():
    global NEW, OUT
    p = argparse.ArgumentParser()
    p.add_argument("--new", default="results/toy")
    p.add_argument("--out", default="Graph/build/base")
    p.add_argument("--only", default="", help="comma-separated parts: delay,bar,phase,rq1delay,partial,rq2,geometry,probe,tables")
    a = p.parse_args()
    NEW = a.new.rstrip("/")
    OUT = a.out
    os.makedirs(OUT, exist_ok=True)
    only = set(filter(None, a.only.split(",")))
    want = lambda k: not only or k in only
    if want("delay"):
        rq1_action_space_delay()
        rq1_action_space_delay_by_sender()
    D0 = None
    if want("bar") or want("probe") or want("tables"):
        D0 = rq1_action_space_bar()
        rq1_receiver_reset(D0)
    if want("phase"):
        rq1_phase()
    if want("rq1delay"):
        rq1_delay()
    if want("partial"):
        rq1_partial_reward()
    if want("rq2"):
        rq2()
    if want("geometry"):
        rq3_geometry()
    if want("probe"):
        rq3_probe_action_space(D0)
    if want("tables"):
        tables(D0)
    open(f"{OUT}/values{'_' + '_'.join(sorted(only)) if only else ''}.txt", "w").write("\n".join(LOG) + "\n")


if __name__ == "__main__":
    main()
