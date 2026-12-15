"""Phase diagram with the L4 criterion 1/n instead of .5 (2026-11-29; no training).

    python -m tankyu.figs.phase [--out Graph/build/allornothing/phase_1n]

Same runs, cumulative majority and drawing as rq1_phase of figs_1128_v2.py (both sequential, NR runs in every cell);
only L4 changes: k >= 2 and unseen > 1/n (was unseen >= .5). k = round(seen * C), C = 12 / 19 / 27 / 37.
Writes rq1_phase_2_1n / rq1_phase_all_1n (.png + .pdf) and phase_1n.md (levels before / after, L4 counts, borderline
cells, per-run unseen distributions).
"""
import argparse
import os
from collections import Counter

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

import tankyu.figs.base as F
import tankyu.figs.allornothing as V
from tankyu.figs.lib.analysis import maj
from tankyu.figs.base import CM, N75, NS, ORDER, RC, runs

JA = V.JA
DS = range(8)
NR = 50  # runs per cell (seeds 1-50, x50 grids 2026-12-10)
OUT = None
md = []


def level_1n(seen, unseen, n):
    k = int(round(seen * N75[n]))
    if k >= 2:
        return 4 if unseen > 1 / n else 3
    return 1 if k == 0 else 2


def save(fig, name):
    fig.savefig(f"{OUT}/{name}.png", dpi=300, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(f"{OUT}/{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(f"  -> {name}.png / .pdf", flush=True)


def collect():
    R = {}
    for sn in ORDER:
        for n in NS:
            for nd in DS:
                rs = list(runs(V.std20(sn, n, nd + 1)).values())
                assert len(rs) == NR, (sn, n, nd, len(rs))
                R[(sn, n, nd)] = rs
    return R


def figures(grid):
    legend = [Patch(color=F.LVCOL(X - 1), label=lab) for X, lab in
              ((1, "L1  seen < 1/C"), (2, "L2  seen = 1/C"), (3, "L3  seen > 1/C"), (4, "L4  L3 + unseen > 1/n"))]
    legend += [Line2D([], [], color="#d62728", ls=F.BSTYLE[X], lw=2.0, label=lab) for X, lab in
               ((1, "L1 | L2"), (2, "L2 | L3"), (3, "L3 | L4"))]
    with plt.rc_context(RC):
        w = 17 * CM
        fig, axes = plt.subplots(1, 2, figsize=(w, w * 0.40), sharey=True)
        for ax, sn in zip(axes, ("gru", "orth")):
            F.phase_panel(ax, grid, sn, 9)
        axes[0].set_ylabel("recipe types n")
        fig.tight_layout(rect=(0, 0.13, 1, 1))
        fig.legend(handles=legend, loc="lower center", ncol=4, frameon=False, handlelength=1.8, columnspacing=1.0,
                   bbox_to_anchor=(.5, 0.0))
        save(fig, "rq1_phase_2_1n")
        fig, axes = plt.subplots(2, 3, figsize=(w, w * 0.80))
        for k, sn in enumerate(ORDER):
            F.phase_panel(axes.flat[k], grid, sn, 7)
            if k % 3 == 0:
                axes.flat[k].set_ylabel("recipe types n")
        axes.flat[-1].axis("off")
        fig.tight_layout()
        axes.flat[-1].legend(handles=legend, loc="center", ncol=1, frameon=False, handlelength=1.8)
        save(fig, "rq1_phase_all_1n")


def main():
    global OUT
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="Graph/build/allornothing/phase")
    OUT = p.parse_args().out
    os.makedirs(OUT, exist_ok=True)
    R = collect()
    U = {n: n * n - N75[n] for n in NS}  # unseen pairs per n
    old, new, g3, info = {}, {}, {}, {}
    for key, rs in R.items():
        sn, n, nd = key
        se = [r["seen"]["both"] for r in rs]
        un = [r["unseen"]["both"] for r in rs]
        lo = [F.level75(a, b, n) for a, b in zip(se, un)]
        ln = [level_1n(a, b, n) for a, b in zip(se, un)]
        old[key], new[key] = maj(lo), maj(ln)
        g3[key] = (float(np.mean(se)), float(np.mean(un)), new[key])
        info[key] = dict(k2=sum(x >= 3 for x in ln), l4=sum(x == 4 for x in ln), l4old=sum(x == 4 for x in lo),
                         gt=sum(u > 1 / n for u in un), un=un, ucount=[int(round(u * U[n])) for u in un], se=se)
    figures(g3)

    md.extend(["# 相図：L4 の基準を 1/n にした版（2026-11-29）", "",
               "新しい学習はしていません。rq1_phase_2 / rq1_phase_all と同じ試行（両者逐次、各セル " + str(NR) + " 試行。"
               "シード 1〜" + str(NR) + "）から描き直しました。"
               "作成：`tankyu/figs/phase.py`（`scripts/phase_1n.sh`、debug-g）。", "",
               "- **変えたのは L4 だけ**：k ≥ 2 かつ 未知 > 1/n（前は 未知 ≥ 0.5）。k = round(既知 × C)、C = 12 / 19 / 27 / 37。",
               f"- **多数決**：前と同じ累積の多数決（{NR} 試行中 {NR // 2} 試行以上が達した最も高い段階）。",
               "- **図**：rq1_phase_2_1n（GRU・直交）、rq1_phase_all_1n（5 種）。PNG と PDF。色・境界線・セルの数字（既知 / 未知の平均）は前と同じ。", "",
               f"未知の組み合わせの数は n=4〜7 で {', '.join(str(U[n]) for n in NS)} 通りです。"
               "評価は greedy なので、各試行の未知の正解率は「正解した未知の組み合わせの数 / この数」です。", ""])

    md.extend(["## 1. 各セルの段階（変更前 → 変更後）", "",
               "「L3→**L4**」のように、変わったセルを太字にしています。", ""])
    changed = []
    for sn in ORDER:
        md.extend([f"### {JA[sn]}", "", "| n | " + " | ".join(f"d={d}" for d in DS) + " |", "|---|" + "---|" * 8])
        for n in NS:
            cells = []
            for d in DS:
                a, b = old[(sn, n, d)], new[(sn, n, d)]
                cells.append(f"L{a}" if a == b else f"L{a}→**L{b}**")
                if a != b:
                    changed.append((sn, n, d, a, b))
            md.append(f"| {n} | " + " | ".join(cells) + " |")
        md.append("")
    md.append(f"変わったセル：{len(changed)} 個。" + ("；".join(f"{JA[s]} n={n} d={d}（L{a}→L{b}）" for s, n, d, a, b in changed)
                                                    if changed else ""))
    md.append("")

    md.extend([f"## 2. L4 のセルの試行数（{NR} 試行中）", "",
               "変更後に L4 になったセルについて、次の数を並べました。",
               f"- **L4 の試行**：k ≥ 2 かつ 未知 > 1/n の試行（多数決ではこの数が {NR // 2} 以上で L4）",
               "- **未知 > 1/n**：k によらず、未知 > 1/n を満たした試行",
               "- **前の L4**：k ≥ 2 かつ 未知 ≥ 0.5 の試行", "",
               "| Sender | n | d | L4 の試行 | 未知 > 1/n | k ≥ 2 | 前の L4 | 未知の平均 |", "|---|---|---|---|---|---|---|---|"])
    for sn in ORDER:
        for n in NS:
            for d in DS:
                if new[(sn, n, d)] == 4:
                    e = info[(sn, n, d)]
                    md.append(f"| {JA[sn]} | {n} | {d} | {e['l4']} | {e['gt']} | {e['k2']} | {e['l4old']} | {np.mean(e['un']):.2f} |")
    md.append("")

    md.extend([f"## 3. 境目に近いセル（L4 の試行が {NR // 2 - 1}〜{NR // 2 + 1}）", "",
               f"多数決の境目は {NR // 2} 試行です。{NR // 2 - 1} 試行なら L3、{NR // 2}〜{NR // 2 + 1} 試行なら L4 です。", "",
               "| Sender | n | d | L4 の試行 | 変更後 | 変更前 |", "|---|---|---|---|---|---|"])
    nb = 0
    for sn in ORDER:
        for n in NS:
            for d in DS:
                e = info[(sn, n, d)]
                if NR // 2 - 1 <= e["l4"] <= NR // 2 + 1:
                    nb += 1
                    md.append(f"| {JA[sn]} | {n} | {d} | {e['l4']} | L{new[(sn, n, d)]} | L{old[(sn, n, d)]} |")
    if not nb:
        md.append("| （なし） | | | | | |")
    md.append("")

    # ---- 4. distributions
    allc = {n: Counter() for n in NS}
    succ = {n: Counter() for n in NS}  # among k >= 2 runs
    for (sn, n, d), e in info.items():
        for c, x in zip(e["ucount"], e["se"]):
            allc[n][c] += 1
            if int(round(x * N75[n])) >= 2:
                succ[n][c] += 1
    md.extend(["## 4. 試行ごとの未知の正解率の分布", "",
               "### 4.1 全セルをまとめた分布（正解した未知の組み合わせの数）", "",
               f"5 種の Sender × d=0〜7 の全試行（n ごとに {5 * 8 * NR} 試行）。括弧内は k ≥ 2 の試行だけの数。"
               "▲ は 1/n を超える最小の数、● は 0.5 以上の最小の数です。", ""])
    for n in NS:
        th1 = min(c for c in range(U[n] + 1) if c / U[n] > 1 / n)
        th5 = min(c for c in range(U[n] + 1) if c / U[n] >= .5)
        md.append(f"- **n={n}**（未知 {U[n]} 通り、1/n = {1 / n:.3f}）：" + "、".join(
            f"{c}{'▲' if c == th1 else ''}{'●' if c == th5 else ''}: {allc[n][c]}（{succ[n][c]}）" for c in range(U[n] + 1)))
    md.append("")
    md.extend(["### 4.2 セルごとの分布", "",
               f"各セルの {NR} 試行について「正解した未知の組み合わせの数: 試行数」。k < 2 の試行は除き、その数を「k<2」に書きました。", ""])
    for sn in ORDER:
        md.extend([f"#### {JA[sn]}", "", "| n | d | 段階（後） | k<2 | 未知の正解数の分布（k ≥ 2 の試行） |", "|---|---|---|---|---|"])
        for n in NS:
            for d in DS:
                e = info[(sn, n, d)]
                cs = Counter(c for c, x in zip(e["ucount"], e["se"]) if int(round(x * N75[n])) >= 2)
                md.append(f"| {n} | {d} | L{new[(sn, n, d)]} | {NR - e['k2']} | "
                          + " ".join(f"{c}:{cs[c]}" for c in sorted(cs)) + f" （/{U[n]}） |")
        md.append("")
    open(f"{OUT}/phase_1n_raw.md", "w").write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
