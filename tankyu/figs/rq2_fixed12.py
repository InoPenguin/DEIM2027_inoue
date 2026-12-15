"""RQ2 / RQ1 with 12 training combinations (2026-12-03; reads runs only, no training).

    python -m tankyu.figs.rq2_fixed12 [--out .../Graph/build/allornothing/fixed12]

  rq2_fixed12_main       main text: 12 training combinations; left values n (K = 2, n = 4-7, coverage 75, 48, 33,
                         24 %), right attributes K (n = 4, K = 2-4, coverage 75, 19, 5 %); columns new d = 0-3
  rq2_cov75_appendix     appendix: coverage 75 % (= rq2_cov75 of fig_rq2_cov75.py, d = 0-2)
  rq1_phase_2_fixed12    phase diagram with 12 training combinations, GRU and orthogonal Sender
  rq1_phase_all_fixed12  the same for the five Senders
Runs: d = 0-2 (game d 1-3) cov_n / cov_k; new d = 3 (game d 4) f12_d4; new d 4-7 (game d 5-8) f12_d58; n = 4, K = 2
(N = 12 = coverage 75 %) c75_seq_d4 / d58 / d58b (as std20 of figs_1128_v2.py). Levels as phase_1n.py with C = 12:
k = round(seen * 12); L1 k = 0, L2 k = 1, L3 k >= 2, L4 k >= 2 and unseen > 1/n; cumulative majority of 20 runs.
Writes values.md (every point and cell, changes from the 75 % diagram, monotonicity in n and K).
"""
import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

import tankyu.figs.rq2_cov75 as R
import tankyu.figs.base as F
import tankyu.figs.allornothing as V
from tankyu.figs.lib.analysis import BSTYLE, LVCOL, maj
from tankyu.figs.base import CM, GN, NS, ORDER, RC, S20, ci, pn, runs, sender_handles, vals
from tankyu.figs.phase import level_1n

JA = V.JA
KS = (2, 3, 4)
ND4 = (0, 1, 2, 3)
DS = range(8)
U12 = {n: n * n - 12 for n in NS}


def n_src(n, sn, gd):
    if n == 4:
        return F.n12_src(4, sn, gd) if gd <= 3 else V.std20(sn, 4, gd)
    if gd <= 3:
        return F.n12_src(n, sn, gd)
    return pn("f12_d4" if gd == 4 else "f12_d58", f"covmp_n{n}k2N12_{GN[sn]}", gd)


def k_src(K, sn, gd):
    if K == 2:
        return n_src(4, sn, gd)
    if gd <= 3:
        return F.k_src(K, 12, sn, gd)
    return pn("f12_d4" if gd == 4 else "f12_d5k", f"covmp_n4k{K}N12_{GN[sn]}", gd)


FIX_N = ("values n", NS, n_src, [1 / n ** 2 for n in NS],
         "values n (coverage " + ", ".join(f"{12 / n ** 2:.0%}" for n in NS) + ")")
FIX_K = ("attributes K", KS, k_src, [4.0 ** -K for K in KS],
         "attributes K (coverage " + ", ".join(f"{12 / 4 ** K:.0%}" for K in KS) + ")")


def rq2_main(out_dir, name="rq2_fixed12_main", halves=(FIX_N, FIX_K), nds=ND4, hfrac=0.50):
    """as fig_rq2_cov75.fig2 with len(nds) columns per half"""
    nc = len(nds)
    bot = 0.14 * 0.50 / hfrac
    with plt.rc_context(RC):
        fig, axes = plt.subplots(2, len(halves) * nc, figsize=(17 * CM, 17 * CM * hfrac), sharey=True, squeeze=False)
        for h, (title, xs, src, chance, xlabel) in enumerate(halves):
            F.rq2_lines(axes[:, nc * h:nc * h + nc], xs, src, chance, [str(x) for x in xs], "", f"{name}[{title}]", nds)
            if h:
                for i in (0, 1):
                    axes[i, nc].spines["left"].set_linewidth(2.0)
        axes[0, 0].set_ylabel("Seen accuracy")
        axes[1, 0].set_ylabel("Unseen accuracy")
        fig.tight_layout(rect=(0, bot, 1, 1 - 0.05 * 0.50 / hfrac), w_pad=0.3)
        for h, (title, *_, xlabel) in enumerate(halves):
            x0, x1 = axes[0, nc * h].get_position().x0, axes[0, nc * h + nc - 1].get_position().x1
            fig.text((x0 + x1) / 2, 1 - 0.03 * 0.50 / hfrac, title, ha="center", va="bottom", fontweight="bold")
            fig.text((x0 + x1) / 2, bot - 0.005, xlabel, ha="center", va="top")
        fig.legend(handles=sender_handles(), loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 0.0),
                   handlelength=2.2, columnspacing=1.0)
        for ext in ("png", "pdf"):
            fig.savefig(f"{out_dir}/{name}.{ext}", bbox_inches="tight", pad_inches=0.02,
                        **(dict(dpi=300) if ext == "png" else {}))
        plt.close(fig)
    F.out(f"  -> {name}.png / .pdf")


def rq2_table(halves=(FIX_N, FIX_K), nds=ND4):
    L = ["| 半分 | x | Sender | 指標 | " + " | ".join(f"d={d}" for d in nds) + " |", "|---|---|---|---|" + "---|" * len(nds)]
    M = {}
    for title, xs, src, _, _ in halves:
        for x in xs:
            for sn in ORDER:
                D = [runs(src(x, sn, nd + 1)) for nd in nds]
                for key in ("seen", "unseen"):
                    cells = []
                    for nd, r in zip(nds, D):
                        m, h = ci(vals(r, key))
                        M[(title, x, sn, key, nd)] = (m, h, len(r))
                        cells.append(f"{m:.3f} ± {h:.3f}（{len(r)}）" if len(r) else "—")
                    L.append(f"| {title} | {x} | {JA[sn]} | {'既知' if key == 'seen' else '未知'} | " + " | ".join(cells) + " |")
    return L, M


def monotone(M, halves=(FIX_N, FIX_K), nds=ND4):
    """pairs (x, next x) where the mean goes up; CI overlap noted"""
    L = ["| 半分 | Sender | 指標 | d | x → 次の x | 平均 | 差 | 95% 区間が重なるか |", "|---|---|---|---|---|---|---|---|"]
    cnt = {}
    for title, xs, *_ in halves:
        for key in ("seen", "unseen"):
            for sn in ORDER:
                for nd in nds:
                    for a, b in zip(xs, xs[1:]):
                        ma, ha, na = M[(title, a, sn, key, nd)]
                        mb, hb, nb = M[(title, b, sn, key, nd)]
                        tot = cnt.setdefault((title, key), [0, 0])
                        if not (na and nb):
                            continue
                        tot[1] += 1
                        if mb > ma + 1e-9:
                            tot[0] += 1
                            L.append(f"| {title} | {JA[sn]} | {'既知' if key == 'seen' else '未知'} | {nd} | {a} → {b} | "
                                     f"{ma:.3f} → {mb:.3f} | +{mb - ma:.3f} | {'重なる' if mb - hb <= ma + ha else '重ならない'} |")
    return L, cnt


def level12(seen, unseen, n):
    k = int(round(seen * 12))
    if k >= 2:
        return 4 if unseen > 1 / n else 3
    return 1 if k == 0 else 2


def phase_grid():
    """{(sender, n, new d): (seen mean, unseen mean, level)} with C = 12, the 75 % levels and per-cell counts"""
    g12, g75, info = {}, {}, {}
    for sn in ORDER:
        for n in NS:
            for nd in DS:
                rs = list(runs(n_src(n, sn, nd + 1)).values())
                r75 = list(runs(V.std20(sn, n, nd + 1)).values())
                se, un = [r["seen"]["both"] for r in rs], [r["unseen"]["both"] for r in rs]
                lv = [level12(a, b, n) for a, b in zip(se, un)]
                g12[(sn, n, nd)] = (float(np.mean(se)) if rs else np.nan, float(np.mean(un)) if rs else np.nan,
                                    maj(lv) if rs else 0)
                g75[(sn, n, nd)] = maj([level_1n(r["seen"]["both"], r["unseen"]["both"], n) for r in r75])
                info[(sn, n, nd)] = dict(N=len(rs), l4=sum(x == 4 for x in lv), k2=sum(x >= 3 for x in lv))
    return g12, g75, info


LEGEND12 = (((1, "L1  seen < 1/12"), (2, "L2  seen = 1/12"), (3, "L3  seen > 1/12"), (4, "L4  L3 + unseen > 1/n")))


def phase(out_dir):
    g12, g75, info = phase_grid()
    legend = [Patch(color=LVCOL(X - 1), label=lab) for X, lab in
              ((1, "L1  seen < 1/12"), (2, "L2  seen = 1/12"), (3, "L3  seen > 1/12"), (4, "L4  L3 + unseen > 1/n"))]
    legend += [Line2D([], [], color="#d62728", ls=BSTYLE[X], lw=2.0, label=lab) for X, lab in
               ((1, "L1 | L2"), (2, "L2 | L3"), (3, "L3 | L4"))]
    F.OUT = out_dir
    with plt.rc_context(RC):
        w = 17 * CM
        # the two-panel rq1_phase_2_fixed12 is replaced by rq1_phase_3_fixed12 (tankyu/toy/phase3.py, 2026-12-03)
        fig, axes = plt.subplots(2, 3, figsize=(w, w * 0.80))
        for k, sn in enumerate(ORDER):
            F.phase_panel(axes.flat[k], g12, sn, 7)
            if k % 3 == 0:
                axes.flat[k].set_ylabel("recipe types n")
        axes.flat[-1].axis("off")
        fig.tight_layout()
        axes.flat[-1].legend(handles=legend, loc="center", ncol=1, frameon=False, handlelength=1.8)
        for ext in ("png", "pdf"):  # F.save is PNG only once figs_1128_v2 is imported
            fig.savefig(f"{out_dir}/rq1_phase_all_fixed12.{ext}", bbox_inches="tight", pad_inches=0.02,
                        **(dict(dpi=300) if ext == "png" else {}))
        plt.close(fig)
    L = ["## 2. 相図（学習 12 通り固定）", "",
         "各セル：段階（既知の平均 / 未知の平均、試行数）。段階は k = round(既知 × 12)、L4 は k ≥ 2 かつ 未知 > 1/n、"
         "20 試行の累積多数決。網羅率 75% 版（rq1_phase_2_1n）から段階が変わったセルは「L3→**L4**」のように太字です。"
         "n=4 は網羅率 75% と同じ設定（同じ試行）なので変わりません。", ""]
    changed = []
    for sn in ORDER:
        L += [f"### {JA[sn]}", "", "| n | " + " | ".join(f"d={d}" for d in DS) + " |", "|---|" + "---|" * 8]
        for n in NS:
            cells = []
            for d in DS:
                se, un, lv = g12[(sn, n, d)]
                a = g75[(sn, n, d)]
                tag = f"L{lv}" if a == lv else f"L{a}→**L{lv}**"
                if a != lv:
                    changed.append((sn, n, d, a, lv, info[(sn, n, d)]["l4"]))
                cells.append(f"{tag}（{se:.2f} / {un:.2f}、{info[(sn, n, d)]['N']}）")
            L.append(f"| {n} | " + " | ".join(cells) + " |")
        L.append("")
    L += ["### 75% 版から段階が変わったセル", "", "| Sender | n | d | 75% 版 | 12 通り | L4 の試行（/20） |", "|---|---|---|---|---|---|"]
    L += [f"| {JA[s]} | {n} | {d} | L{a} | L{b} | {l4} |" for s, n, d, a, b, l4 in changed] or ["| （なし） | | | | | |"]
    L += ["", f"変わったセル：{len(changed)} 個。", "",
          f"未知の組み合わせの数は n=4〜7 で {', '.join(str(U12[n]) for n in NS)} 通りです。", ""]
    missing = [(k, v["N"]) for k, v in info.items() if v["N"] != 20]
    if missing:
        L += ["**試行数が 20 でないセル**：" + "、".join(f"{JA[s]} n={n} d={d}（{N}）" for (s, n, d), N in missing), ""]
    return L


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="Graph/build/allornothing/fixed12")
    p.add_argument("--d04", action="store_true",
                   help="only rq2_fixed12_main_d04 (new d 0-4; K = 3, 4 at d 4 from f12_d5k) and values_d04.md")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.d04:  # 2026-12-05
        nds = (0, 1, 2, 3, 4)
        rq2_main(a.out, "rq2_fixed12_main_d04", nds=nds, hfrac=0.47)
        T, M = rq2_table(nds=nds)
        mono, cnt = monotone(M, nds=nds)
        md = ["# rq2_fixed12_main_d04 の数値（2026-12-05）", "",
              "両者逐次（全か無か）、シード 1–20、新しい d=0–4。平均 ± 95% 信頼区間の半幅（t 分布）（試行数）。"
              "d=4：n は f12_d58 / c75_seq_d58(b)、K=3・4 は f12_d5k。作成：`tankyu/figs/rq2_fixed12.py --d04`。", ""]
        md += T + ["", "## n・K が増えると正解率が上がる箇所", ""]
        md += [f"- {t}・{'既知' if k == 'seen' else '未知'}：{c[0]} / {c[1]} 組で上がる" for (t, k), c in cnt.items()]
        md += [""] + mono + [""]
        open(f"{a.out}/values_d04.md", "w").write("\n".join(md) + "\n")
        print("\n".join(md), flush=True)
        return
    rq2_main(a.out)
    R.fig2("rq2_cov75_appendix", [R.COV_N, R.COV_K], 0.50, a.out)
    T, M = rq2_table()
    mono, cnt = monotone(M)
    md = ["# 学習 12 通り固定の図の数値（2026-12-03）", "",
          "両者逐次、シード 1–20、新しい d。平均 ± 95% 信頼区間の半幅（t 分布）（試行数）。"
          "作成：`tankyu/figs/rq2_fixed12.py`（`scripts/fig_fixed12.sh`、debug-g）。", "",
          "## 1. rq2_fixed12_main の各点", ""] + T + [""]
    md += phase(a.out)
    md += ["## 3. n・K が増えると正解率が上がる箇所", "",
           "隣り合う x（n=4→5→6→7、K=2→3→4）で平均が上がった組をすべて並べました。"]
    md += [f"- {t}・{'既知' if k == 'seen' else '未知'}：{c[0]} / {c[1]} 組で上がる" for (t, k), c in cnt.items()]
    md += [""] + mono + [""]
    open(f"{a.out}/values.md", "w").write("\n".join(md) + "\n")
    open(f"{a.out}/values.txt", "w").write("\n".join(F.LOG) + "\n")
    print("\n".join(md), flush=True)


if __name__ == "__main__":
    main()
