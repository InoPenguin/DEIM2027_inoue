"""Partial reward as the default (request of 2026-12-03; reads runs only, no training).

    python -m tankyu.toy.figs_part2 [--out Graph/revise_ver1_partial/v2] [--only phase,reset,rq2,probe,geometry,paired]

Partial reward = R = (right attributes) / K during training; evaluation unchanged (all attributes right). Both
sequential, K = 2, coverage 75 % (B.3 split, the same split for the same seed), seeds 1-NR (NR runs per cell, 4 NR per
point when n = 4-7 are pooled). Run directories (explicit, no remapping):
  partial         new d 0-3 c75_part_d14; new d 4-7 c75_part_d58 (seeds 1-10) + c75_part_d58b (11-20)
  all-or-nothing  new d 0-2 c75_seq_d13; d 3 c75_seq_d4; d 4-7 c75_seq_d58 (1-10) + c75_seq_d58b (11-20)
  partial + reset c75_part_rr_seq (Receiver and its Adam re-initialised after updates 2500, 5000, 7500), new d 0-3
  RQ2 12 training combinations, partial: n = 4, K = 2 = the partial cell above; n = 5-7 / K = 3, 4: d 0-2 cov_n_part /
  cov_k_part, d 3-4 f12_part_d45
Outputs (PNG 300 dpi + PDF):
  1 rq1_phase_3_1n_part, rq1_phase_all_1n_part   levels as phase_1n.py (C = 12 / 19 / 27 / 37, L4 = k >= 2 and
                                                  unseen > 1/n), majority of 20 runs
  2 rq1_reward_reset_part                         left all-or-nothing vs partial (5 Senders, d 0-7), right partial
                                                  with / without Receiver reset (d 0-3)
  3 rq2_fixed12_main_part (+ _n_part / _k_part)   d 0-4
  4 rq3_probe_seq_part                            ingredient / goal probe and interaction share, d 0, succeeded runs
  5 rq3_geometry_part (+ _all_d)                  linear / non-expansive / orthogonal, n = 4, 5, succeeded runs, d 0-3
                                                  recomputed from the saved partial-reward models
  6 tables in values.md (paired differences: pairs = the same (n, seed))
"""
import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

import tankyu.toy.fig_fixed12 as X
import tankyu.toy.fig_paired as PR
import tankyu.toy.figs_1128 as F
import tankyu.toy.figs_1128_v2 as V
from tankyu.toy.analysis import BSTYLE, LVCOL, load, load_sender, maj
from tankyu.toy.figs_1128 import CM, COLOR, GN, LABEL, LS, MARKER, NS, ORDER, RC, S10, S20, c75, ci, pn, runs, vals
from tankyu.toy.phase_1n import NR, level_1n

JA = V.JA
S1120 = range(11, 51)  # seeds 11-50 since 2026-12-10 (x50 grids)
DS = tuple(range(8))
ND4 = (0, 1, 2, 3)
OUT = None
MD = []


def part(sn, n, gd):
    if gd <= 4:
        return pn("c75_part_d14", c75(n, sn), gd, S20)
    return {**pn("c75_part_d58", c75(n, sn), gd, S10), **pn("c75_part_d58b", c75(n, sn), gd, S1120)}


def allr(sn, n, gd):
    return V.std20(sn, n, gd)


def part_rr(sn, n, gd):
    return pn("c75_part_rr_seq", "rr_" + c75(n, sn), gd, S20)


def pooled(src, sn, nd):
    return {(n, s): r for n in NS for s, r in runs(src(sn, n, nd + 1)).items()}


def save(fig, name):
    fig.savefig(f"{OUT}/{name}.png", dpi=300, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(f"{OUT}/{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(f"  -> {name}.png / .pdf", flush=True)


def cell(m, h, N):
    return f"{m:.3f} ± {h:.3f}（{N}）" if N else "—（0）"


# ------------------------------------------------------------------------------------------------ 1. phase diagram
def phase():
    grid, cnt = {}, {}
    for sn in ORDER:
        for n in NS:
            for nd in DS:
                rs = list(runs(part(sn, n, nd + 1)).values())
                se, un = [r["seen"]["both"] for r in rs], [r["unseen"]["both"] for r in rs]
                lv = [level_1n(a, b, n) for a, b in zip(se, un)]
                grid[(sn, n, nd)] = (float(np.mean(se)), float(np.mean(un)), maj(lv))
                cnt[(sn, n, nd)] = (len(rs), sum(x == 4 for x in lv))
    labels = ((1, "L1  seen < 1/C"), (2, "L2  seen = 1/C"), (3, "L3  seen > 1/C"), (4, "L4  L3 + unseen > 1/n"))
    draw_phase(grid, labels, "rq1_phase_3_1n_part", "rq1_phase_all_1n_part")
    MD.extend(["## 1. 相図（部分報酬、L4 = k ≥ 2 かつ 未知 > 1/n）", "",
               "セル：段階（既知 / 未知の平均、L4 の試行数 / 試行数）。k = round(既知 × C)、C = 12 / 19 / 27 / 37。"
               f"{NR} 試行の累積多数決。", ""])
    phase_table(grid, cnt)


def phase_table(grid, cnt, ref=None):
    """ref: {(sn, n, d): level} to compare with; changed cells are shown as L3→**L4**"""
    for sn in ORDER:
        MD.extend([f"### {JA[sn]}", "", "| n | " + " | ".join(f"d={d}" for d in DS) + " |", "|---|" + "---|" * 8])
        for n in NS:
            cells = []
            for d in DS:
                se, un, lv = grid[(sn, n, d)]
                tag = f"L{lv}" if ref is None or ref[(sn, n, d)] == lv else f"L{ref[(sn, n, d)]}→**L{lv}**"
                cells.append(f"{tag}（{se:.2f} / {un:.2f}、{cnt[(sn, n, d)][1]}/{cnt[(sn, n, d)][0]}）")
            MD.append(f"| {n} | " + " | ".join(cells) + " |")
        MD.append("")
    bad = [(k, v[0]) for k, v in cnt.items() if v[0] != NR]
    if bad:
        MD.extend([f"**試行数が {NR} でないセル**：" + "、".join(f"{JA[s]} n={n} d={d}（{N}）" for (s, n, d), N in bad), ""])


def phase_cells(src, level):
    grid, cnt = {}, {}
    for sn in ORDER:
        for n in NS:
            for nd in DS:
                rs = list(runs(src(n, sn, nd + 1)).values())
                se, un = [r["seen"]["both"] for r in rs], [r["unseen"]["both"] for r in rs]
                lv = [level(a, b, n) for a, b in zip(se, un)]
                grid[(sn, n, nd)] = (float(np.mean(se)) if rs else np.nan, float(np.mean(un)) if rs else np.nan,
                                     maj(lv) if rs else 0)
                cnt[(sn, n, nd)] = (len(rs), sum(x == 4 for x in lv))
    return grid, cnt


def phase12():
    """12 training combinations, partial reward (C = 12): n = 4 = the 75 % cell, n = 5-7 cov_n_part / f12_part_d45 /
    f12_part_d68. Changed levels against the partial-reward 75 % diagram (rq1_phase_all_1n_part) are marked."""
    g12, c12 = phase_cells(n_src, X.level12)
    g75, _ = phase_cells(lambda n, sn, gd: part(sn, n, gd), level_1n)
    draw_phase(g12, X.LEGEND12, "rq1_phase_3_fixed12_part", "rq1_phase_all_fixed12_part")
    MD.extend(["## 1b. 相図（部分報酬、学習 12 通り固定、C = 12）", "",
               "セル：段階（既知 / 未知の平均、L4 の試行数 / 試行数）。k = round(既知 × 12)、L4 は k ≥ 2 かつ 未知 > 1/n、"
               f"{NR} 試行の累積多数決。部分報酬・網羅率 75% 版（rq1_phase_all_1n_part）から段階が変わったセルは"
               "「L3→**L4**」。n=4 は 75% と同じ試行。", ""])
    phase_table(g12, c12, {k: v[2] for k, v in g75.items()})
    ch = [(k, g75[k][2], v[2]) for k, v in g12.items() if g75[k][2] != v[2]]
    MD.extend([f"75% 版から段階が変わったセル：{len(ch)} 個（"
               + "、".join(f"{JA[s]} n={n} d={d} L{a}→L{b}" for (s, n, d), a, b in ch) + "）", ""])


def draw_phase(grid, labels, name3, nameall):
    legend = [Patch(color=LVCOL(x - 1), label=lab) for x, lab in labels]
    legend += [Line2D([], [], color="#d62728", ls=BSTYLE[x], lw=2.0, label=lab) for x, lab in
               ((1, "L1 | L2"), (2, "L2 | L3"), (3, "L3 | L4"))]
    with plt.rc_context(RC):
        w = 17 * CM
        fig, axes = plt.subplots(1, 3, figsize=(w, w * 0.40), sharey=True)
        for ax, sn in zip(axes, ("gru", "linear", "orth")):
            F.phase_panel(ax, grid, sn, 7)
        axes[0].set_ylabel("recipe types n")
        fig.tight_layout(rect=(0, 0.17, 1, 1), w_pad=0.6)
        fig.legend(handles=legend, loc="lower center", ncol=4, frameon=False, handlelength=1.8, columnspacing=1.0,
                   bbox_to_anchor=(.5, 0.0))
        save(fig, name3)
        fig, axes = plt.subplots(2, 3, figsize=(w, w * 0.80))
        for k, sn in enumerate(ORDER):
            F.phase_panel(axes.flat[k], grid, sn, 7)
            if k % 3 == 0:
                axes.flat[k].set_ylabel("recipe types n")
        axes.flat[-1].axis("off")
        fig.tight_layout()
        axes.flat[-1].legend(handles=legend, loc="center", ncol=1, frameon=False, handlelength=1.8)
        save(fig, nameall)


# ---------------------------------------------------------------------------------- 2. reward and Receiver reset
def reward_reset():
    """rq1_reward_reset_part (2026-12-04: partial reward with / without Receiver reset only, d 0-3). The table of
    all-or-nothing vs partial (d 0-7) is still written to values*.md, not drawn."""
    T = ["## 2. Receiver reset（部分報酬、rq1_reward_reset_part）", "",
         "n=4〜7 をまとめた平均 ± 95% 信頼区間の半幅（t 分布）（試行数）。図は部分報酬での reset の有無のみ"
         "（12/04 の指示）。全か無か vs 部分報酬は表だけ残す。", "",
         "### 参考：全か無か vs 部分報酬（図なし）", "",
         "| Sender | 報酬 | 指標 | " + " | ".join(f"d={d}" for d in DS) + " |", "|---|---|---|" + "---|" * 8]
    short = []
    for sn in ORDER:
        for src, solid, lab in ((allr, False, "全か無か"), (part, True, "部分報酬")):
            D = [pooled(src, sn, nd) for nd in DS]
            short += [(sn, nd, len(r)) for nd, r in zip(DS, D) if not solid and len(r) < 4 * NR]
            for key in ("seen", "unseen"):
                mh = [ci(vals(r, key)) for r in D]
                T.append(f"| {JA[sn]} | {lab} | {'既知' if key == 'seen' else '未知'} | "
                         + " | ".join(cell(m, h, len(r)) for (m, h), r in zip(mh, D)) + " |")
    T += ["", f"全か無かで試行数が {4 * NR} に満たない点：" + ("、".join(f"{JA[s]} d={d}（{N}）" for s, d, N in short)
                                                if short else f"なし（d=4〜7 もすべて {4 * NR} 試行）"), "",
          "### 図：部分報酬のもとでの Receiver reset", "",
          "| Sender | reset | 指標 | " + " | ".join(f"d={d}" for d in ND4) + " |", "|---|---|---|" + "---|" * 4]
    with plt.rc_context(RC):
        w = 10 * CM
        fig, Rr = plt.subplots(2, 1, figsize=(w, w * 0.95), sharex=True)
        for k, sn in enumerate(ORDER):
            off = (k - 2) * 0.05
            for src, solid, lab in ((part, False, "なし"), (part_rr, True, "あり")):
                D = [pooled(src, sn, nd) for nd in ND4]
                for i, key in enumerate(("seen", "unseen")):
                    mh = [ci(vals(r, key)) for r in D]
                    Rr[i].errorbar(np.array(ND4) + off, [m for m, _ in mh], [h for _, h in mh], color=COLOR[sn],
                                   marker=MARKER[sn], ms=3.2, lw=1.2, ls="-" if solid else "--", capsize=1.3,
                                   elinewidth=0.6, mfc=COLOR[sn] if solid else "white")
                    T.append(f"| {JA[sn]} | {lab} | {'既知' if key == 'seen' else '未知'} | "
                             + " | ".join(cell(m, h, len(r)) for (m, h), r in zip(mh, D)) + " |")
        for i in (0, 1):
            F.style_ax(Rr[i])
            Rr[i].set_xticks(ND4)
            Rr[i].set_xlim(-0.4, ND4[-1] + 0.4)
            Rr[i].set_ylim(-0.03, 1.03)
        Rr[1].set_xlabel("delay d")
        Rr[0].set_ylabel("Seen accuracy")
        Rr[1].set_ylabel("Unseen accuracy")
        hs = [Line2D([], [], color=COLOR[s], marker=MARKER[s], ms=3.2, lw=1.2, label=LABEL[s]) for s in ORDER]
        hs += [Line2D([], [], color="#444444", ls="--", marker="o", mfc="white", ms=3.2, lw=1.2, label="no reset"),
               Line2D([], [], color="#444444", ls="-", marker="o", ms=3.2, lw=1.2, label="with reset")]
        fig.tight_layout(rect=(0, 0.24, 1, 1), h_pad=0.4)
        fig.legend(handles=hs, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.0),
                   handlelength=2.0, columnspacing=0.9)
        save(fig, "rq1_reward_reset_part")
    MD.extend(T + [""])


def reset_diff():
    """2026-12-04, replaces the 10-line rq1_reward_reset_part:
    A rq1_reset_diff_part        Delta = with - without reset per Sender (5 lines), paired over the same (n, seed)
                                 (same seed = same 75 % split), mean +- 95 % t interval of the differences, d 0-3
    B rq1_reset_by_sender_part   one column per Sender, with / without reset (2 lines), absolute accuracy, d 0-3"""
    T = ["## 2b. Receiver reset の差分（部分報酬、rq1_reset_diff_part / rq1_reset_by_sender_part）", "",
         "Δ = reset あり − なし。同じ (n, シード) の対の差（同じシード = 同じ 75% 分割）、n=4〜7 をまとめる。"
         "平均 [95% 区間]（対の数）、† = 区間が 0 をまたぐ。", "",
         "| Sender | 指標 | " + " | ".join(f"d={d}" for d in ND4) + " |", "|---|---|" + "---|" * 4]
    P = {(sn, src.__name__, nd): pooled(src, sn, nd) for sn in ORDER for src in (part, part_rr) for nd in ND4}
    with plt.rc_context(RC):
        # A: differences
        w = 10 * CM
        fig, ax2 = plt.subplots(2, 1, figsize=(w, w * 0.95), sharex=True)
        for k, sn in enumerate(ORDER):
            off = (k - 2) * 0.06
            for i, key in enumerate(("seen", "unseen")):
                ds = [PR.paired(P[(sn, "part_rr", nd)], P[(sn, "part", nd)], lambda r: r[key]["both"]) for nd in ND4]
                mh = [ci(d) for d in ds]
                ax2[i].errorbar(np.array(ND4) + off, [m for m, _ in mh], [h for _, h in mh], color=COLOR[sn],
                                marker=MARKER[sn], ms=3.2, lw=1.2, ls=LS.get(sn, "-"), capsize=1.3, elinewidth=0.6)
                T.append(f"| {JA[sn]} | {'既知' if key == 'seen' else '未知'} | " + " | ".join(PR.fmt(d) for d in ds) + " |")
        for i, lab in enumerate(("Δ seen accuracy\n(reset − no reset)", "Δ unseen accuracy\n(reset − no reset)")):
            ax2[i].axhline(0, color="black", lw=0.8)
            ax2[i].grid(alpha=0.3)
            ax2[i].set_ylim(-0.4, 0.4)
            ax2[i].set_yticks([-0.4, -0.2, 0, 0.2, 0.4])
            ax2[i].set_ylabel(lab)
            ax2[i].set_xticks(ND4)
            ax2[i].set_xlim(-0.4, ND4[-1] + 0.4)
        ax2[1].set_xlabel("delay d")
        hs = [Line2D([], [], color=COLOR[s], marker=MARKER[s], ms=3.2, lw=1.2, ls=LS.get(s, "-"), label=LABEL[s])
              for s in ORDER]
        fig.tight_layout(rect=(0, 0.17, 1, 1), h_pad=0.4)
        fig.legend(handles=hs, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.0),
                   handlelength=2.0, columnspacing=0.9)
        save(fig, "rq1_reset_diff_part")
        # B: small multiples
        w = 17 * CM
        fig, ax = plt.subplots(2, 5, figsize=(w, w * 0.42), sharex=True, sharey=True)
        for j, sn in enumerate(ORDER):
            for src, solid in ((part, False), (part_rr, True)):
                for i, key in enumerate(("seen", "unseen")):
                    mh = [ci(vals(P[(sn, src.__name__, nd)], key)) for nd in ND4]
                    ax[i, j].errorbar(ND4, [m for m, _ in mh], [h for _, h in mh], color=COLOR[sn], marker=MARKER[sn],
                                      ms=3.0, lw=1.2, ls="-" if solid else "--", capsize=1.3, elinewidth=0.6,
                                      mfc=COLOR[sn] if solid else "white")
            ax[0, j].set_title(LABEL[sn], fontsize=8)
            for i in (0, 1):
                F.style_ax(ax[i, j])
                ax[i, j].set_xticks(ND4)
                ax[i, j].set_xlim(-0.4, ND4[-1] + 0.4)
            ax[1, j].set_xlabel("delay d")
        ax[0, 0].set_ylabel("Seen accuracy")
        ax[1, 0].set_ylabel("Unseen accuracy")
        hs = [Line2D([], [], color="#444444", ls="--", marker="o", mfc="white", ms=3.0, lw=1.2, label="no reset"),
              Line2D([], [], color="#444444", ls="-", marker="o", ms=3.0, lw=1.2, label="with reset")]
        fig.tight_layout(rect=(0, 0.07, 1, 1), h_pad=0.4, w_pad=0.3)
        fig.legend(handles=hs, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.0))
        save(fig, "rq1_reset_by_sender_part")
    MD.extend(T + [""])


# ----------------------------------------------------------------------------------------------- 3. RQ2 fixed 12
def n_src(n, sn, gd):
    if n == 4:
        return part(sn, 4, gd)
    if gd <= 3:
        return pn("cov_n_part", f"covmp_n{n}k2N12_{GN[sn]}", gd)
    return pn("f12_part_d45" if gd <= 5 else "f12_part_d68", f"covmp_n{n}k2N12_{GN[sn]}", gd)


def k_src(K, sn, gd):
    if K == 2:
        return n_src(4, sn, gd)
    return pn("cov_k_part" if gd <= 3 else "f12_part_d45", f"covmp_n4k{K}N12_{GN[sn]}", gd)


ND5 = (0, 1, 2, 3, 4)
FIX_N = ("values n", NS, n_src, [1 / n ** 2 for n in NS], X.FIX_N[4])
FIX_K = ("attributes K", X.KS, k_src, [4.0 ** -K for K in X.KS], X.FIX_K[4])


def rq2(nds=ND5, tag=""):
    X.rq2_main(OUT, f"rq2_fixed12_main_part{tag}", (FIX_N, FIX_K), nds, 0.47)
    X.rq2_main(OUT, f"rq2_fixed12_n_part{tag}", (FIX_N,), nds, 0.50)
    X.rq2_main(OUT, f"rq2_fixed12_k_part{tag}", (FIX_K,), nds, 0.50)
    T, M = X.rq2_table((FIX_N, FIX_K), nds)
    mono, cnt = X.monotone(M, (FIX_N, FIX_K), nds)
    MD.extend([f"## 3. RQ2：学習 12 通り固定、部分報酬、d=0〜{nds[-1]}（rq2_fixed12_main_part{tag} / _n_part{tag} / "
               f"_k_part{tag}）", "",
               "平均 ± 95% 信頼区間の半幅（試行数）。", ""] + T + ["", "### n・K が増えると正解率が上がる箇所", ""]
              + [f"- {t}・{'既知' if k == 'seen' else '未知'}：{c[0]} / {c[1]} 組で上がる" for (t, k), c in cnt.items()]
              + [""] + mono + [""])


# ------------------------------------------------------------------------------------------------------ 4. probe
def succeeded(sn, nd=0, src=None):
    return {k: r for k, r in pooled(src or part, sn, nd).items() if r["seen"]["both"] >= .9}


def probe(src=None, name="rq3_probe_seq_part", rw="部分報酬"):
    """src None = partial; probe(allr, "rq3_probe_seq", "全か無か") = the all-or-nothing version (2026-12-05)"""
    T = [f"## 4. 位置プローブと交互作用率（{name}）", "",
         f"両者逐次、{rw}、新しい d=0、n=4〜7 をまとめて、成功試行（既知 ≥ 0.9）。平均 ± 95% 信頼区間の半幅。"
         f"成功試行が {V.FEW} 未満の棒はハッチング。", "",
         "| Sender | 成功 / 試行 | 素材の位置プローブ（未知） | ゴールの位置プローブ（未知） | 交互作用率 |", "|---|---|---|---|---|"]
    with plt.rc_context(RC):
        fig, axes = plt.subplots(1, 3, figsize=(17 * CM, 17 * CM * 0.34), sharey=True)
        few = False
        for i, (lab, f) in enumerate(V.METS):
            ax = axes[i]
            for k, sn in enumerate(ORDER):
                ok = list(succeeded(sn, src=src).values())
                v = np.array([f(r) for r in ok])
                if len(v):
                    V.probe_bar(ax, k, 0.7, v, F.bar_kw(sn), COLOR[sn])
                few = few or 0 < len(ok) < V.FEW
                ax.text(k, 1.02, f"{len(ok)} run{'' if len(ok) == 1 else 's'}", ha="center", va="bottom", fontsize=6.5)  # not "n=" (n = recipe types)
            ax.set_title(lab.replace("\n", " "), fontsize=9)
            F.bar_ax(ax)
            ax.set_ylim(0, 1.12)
            ax.set_xticks(range(5), ["GRU", "GRU\n(input\nonce)", "Linear", "Non-\nexpans.\nlinear", "Ortho-\ngonal"],
                          fontsize=7)
        fig.tight_layout(rect=(0, 0.1 if few else 0, 1, 1), w_pad=0.6)
        if few:  # the hatch legend only when some bar has 1 .. FEW-1 succeeded runs (GRU (input once) is grey by style)
            hs = [Patch(facecolor="white", edgecolor="#444444", hatch="////", lw=0.6, label=f"< {V.FEW} succeeded runs")]
            fig.legend(handles=hs, loc="lower center", frameon=False, bbox_to_anchor=(0.5, 0.0), fontsize=8)
        save(fig, name)
    for sn in ORDER:
        ok = list(succeeded(sn, src=src).values())
        cells = []
        for _, f in V.METS:
            v = [f(r) for r in ok]
            cells.append(cell(*ci(v), len(v)) if len(v) > 1 else (f"{v[0]:.3f}（1）" if v else "—（0）"))
        T.append(f"| {JA[sn]} | {len(ok)} / {4 * NR} | " + " | ".join(cells) + " |")
    MD.extend(T + [""])


# --------------------------------------------------------------------------------------------------- 5. geometry
def geometry_runs():
    from tankyu.toy.geometry import RANDOM_COS, geometry
    R, miss = [], []
    for sn in F.GEO_S:
        for n in (4, 5):
            for nd in ND4:
                for s, p in part(sn, n, nd + 1).items():
                    r = load(p)
                    if r is None or r["seen"]["both"] < 0.9:
                        continue
                    if not os.path.exists(p[:-5] + ".pt"):
                        miss.append(p)
                        continue
                    g = geometry(load_sender(p[:-5] + ".pt"), n, 2 * (nd + 1))
                    R.append(dict(sender=sn, n=n, nd=nd, seed=s, unseen=r["unseen"]["both"], **g))
    return R, miss, RANDOM_COS


def geometry():
    R, miss, rcos = geometry_runs()
    nmin = {nd: min(sum(r["sender"] == sn and r["nd"] == nd for r in R) for sn in F.GEO_S) for nd in ND4}
    main_d = 3 if nmin[3] >= 3 else 2
    rnd = Line2D([], [], color="#444444", ls=":", lw=0.9, label="random directions")
    with plt.rc_context(RC):
        fig, (a, b) = plt.subplots(1, 2, figsize=(8 * CM, 8 * CM * 0.72))
        F.geo_panel(a, b, R, main_d, rcos)
        a.set_ylabel("|cos|")
        b.set_ylabel("norm")
        a.set_title(f"angle (d = {main_d})")
        b.set_title("magnitude")
        fig.tight_layout(rect=(0, 0.2, 1, 1), w_pad=0.6)
        fig.legend(handles=F.sender_handles(F.GEO_S) + [rnd], loc="lower center", ncol=2, frameon=False,
                   bbox_to_anchor=(0.5, 0.0), handlelength=1.8, columnspacing=0.8, fontsize=8)
        save(fig, "rq3_geometry_part")
        fig, axes = plt.subplots(2, 4, figsize=(17 * CM, 17 * CM * 0.50), sharey="row")
        for j, nd in enumerate(ND4):
            F.geo_panel(axes[0, j], axes[1, j], R, nd, rcos)
            axes[0, j].set_title(f"d = {nd}")
            axes[0, j].set_xlabel("")
        axes[0, 0].set_ylabel("|cos|")
        axes[1, 0].set_ylabel("norm")
        F.legend_below(fig, F.sender_handles(F.GEO_S) + [rnd], 4, 0.07)
        save(fig, "rq3_geometry_all_d_part")
    T = ["## 5. 幾何（部分報酬の成功試行で再計算、rq3_geometry_part / rq3_geometry_all_d_part）", "",
         f"両者逐次、n=4, 5、成功試行（既知 ≥ 0.9）の保存モデルから計算。本文用の図は d={main_d}"
         f"（d=3 の成功試行が最も少ない Sender で {nmin[3]} 試行{'、3 未満なので d=2' if main_d == 2 else ''}）。"
         f"|cos| は試行の平均 ± SD、ノルムは試行の幾何平均。点線 = {rcos:.4f}（64 次元の独立な一様ランダム方向）。"
         + (f"モデルがなく除いた試行：{len(miss)}" if miss else ""), "",
         "### 成功試行の数（n=4 / n=5）", "", "| Sender | " + " | ".join(f"d={d}" for d in ND4) + " |", "|---|" + "---|" * 4]
    for sn in F.GEO_S:
        T.append(f"| {JA[sn]} | " + " | ".join(
            f"{sum(r['sender'] == sn and r['nd'] == d for r in R)}（{sum(r['sender'] == sn and r['nd'] == d and r['n'] == 4 for r in R)}"
            f" / {sum(r['sender'] == sn and r['nd'] == d and r['n'] == 5 for r in R)}）" for d in ND4) + " |")
    for nd in ND4:
        T += ["", f"### d={nd}（時刻 t = 0〜{2 * (nd + 1) - 1}）", "", "| Sender | 指標 | 各時刻 |", "|---|---|---|"]
        for sn in F.GEO_S:
            rs = [r for r in R if r["sender"] == sn and r["nd"] == nd]
            if not rs:
                T.append(f"| {JA[sn]} | — | 成功試行なし |")
                continue
            cos = np.array([r["cos"] for r in rs])
            nrm = np.array([(np.array(r["norm_ing"]) + np.array(r["norm_goal"])) / 2 for r in rs])
            sd = cos.std(0, ddof=1) if len(rs) > 1 else np.zeros(cos.shape[1])
            T.append(f"| {JA[sn]} | |cos| | " + " ".join(f"{m:.3f}±{s:.3f}" for m, s in zip(cos.mean(0), sd)) + " |")
            T.append(f"| {JA[sn]} | ノルム（幾何平均） | " + " ".join(f"{v:.2f}" for v in 10 ** np.log10(nrm).mean(0)) + " |")
    MD.extend(T + [""])


# ---------------------------------------------------------------------------------------------------- 6. paired
def paired():
    T = ["## 6. シードごとに対にした差（部分報酬、網羅率 75%、n=4〜7）", "",
         "対 = 同じ (n, シード)。平均の差 [95% 信頼区間]（対の数）、t 分布。**†** = 区間が 0 をまたぐ。", ""]
    pairs = (("orth", "linear"), ("orth", "spec"), ("linear", "gru1"))
    for key, f in (("未知", PR.unseen), ("既知", PR.seen)):
        T += [f"### {key}の正解率", "", "| 差 | " + " | ".join(f"d={d}" for d in DS) + " |", "|---|" + "---|" * 8]
        for a, b in pairs:
            T.append(f"| {JA[a]} − {JA[b]} | " + " | ".join(
                PR.fmt(PR.paired(pooled(part, a, nd), pooled(part, b, nd), f)) for nd in DS) + " |")
        T.append("")
    goal = lambda r: F.probe_of(r, "goal")
    A, B = succeeded("orth"), succeeded("linear")
    T += ["### ゴールの位置プローブ（未知）：d=0 の成功試行、直交 − 線形", "",
          "| 対にした差（両方とも成功した (n, シード)） | 対にしない差（Welch、試行数は 直交 / 線形） |", "|---|---|",
          f"| {PR.fmt(PR.paired(A, B, goal))} | {PR.welch([goal(r) for r in A.values()], [goal(r) for r in B.values()])} |", ""]
    MD.extend(T)


PARTS = {"phase": phase, "reset": reward_reset, "rq2": rq2, "probe": probe, "geometry": geometry, "paired": paired,
         "phase12": phase12, "reset_diff": reset_diff,
         "probe_all": lambda: probe(allr, "rq3_probe_seq", "全か無か"),  # all-or-nothing version, use with --out
         "rq2_d02": lambda: rq2((0, 1, 2), "_d02")}  # interim RQ2 before f12_part_d45 (2026-12-04)
DEFAULT = [k for k in PARTS if k not in ("phase12", "rq2_d02", "reset_diff", "probe_all")]  # phase12 needs f12_part_d68 (2026-12-04): run with --only phase12


def main():
    global OUT
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="Graph/revise_ver1_partial/v2")
    p.add_argument("--only", default="", help="comma or colon separated: " + ",".join(PARTS))
    a = p.parse_args()
    OUT = a.out
    os.makedirs(OUT, exist_ok=True)
    only = [k for k in a.only.replace(":", ",").split(",") if k] or DEFAULT
    MD.extend(["# 部分報酬をデフォルトにした版の図と数値（2026-12-03）", "",
               "学習は部分報酬（R = 正しい属性の数 / K）、評価はすべての属性が正しい割合。両者逐次、K=2、網羅率 75%"
               f"（RQ2 以外）、シード 1〜{NR}。作成：`tankyu/toy/figs_part2.py`（`scripts/figs_part2.sh`、debug-g）。", ""])
    for k in only:
        PARTS[k]()
    name = "values" + ("" if only == DEFAULT else "_" + "_".join(only))
    open(f"{OUT}/{name}.md", "w").write("\n".join(MD) + "\n")
    print("\n".join(MD), flush=True)


if __name__ == "__main__":
    main()
