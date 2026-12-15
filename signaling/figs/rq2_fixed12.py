import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import signaling.figs.base as F
import signaling.figs.allornothing as V
from signaling.figs.base import maj
from signaling.toy.grids import cond_name
from signaling.figs.base import CM, NS, ORDER, RC, S50, ci, pn, runs, sender_handles, vals

KS = (2, 3, 4)
ND4 = (0, 1, 2, 3)
DS = range(8)


# 学習 12 通り固定で n を変える条件の結果ファイル
def n_src(n, sn, gd):
    if n == 4:
        return F.n12_src(4, sn, gd) if gd <= 3 else V.std20(sn, 4, gd)
    if gd <= 3:
        return F.n12_src(n, sn, gd)
    return pn("f12_d4" if gd == 4 else "f12_d58", cond_name(n, 2, 12, sn), gd)


# 学習 12 通り固定で K を変える条件の結果ファイル
def k_src(K, sn, gd):
    if K == 2:
        return n_src(4, sn, gd)
    if gd <= 3:
        return F.k_src(K, 12, sn, gd)
    return pn("f12_d4" if gd == 4 else "f12_d5k", cond_name(4, K, 12, sn), gd)


FIX_N = ("values n", NS, n_src, [1 / n ** 2 for n in NS],
         "values n (coverage " + ", ".join(f"{12 / n ** 2:.0%}" for n in NS) + ")")
FIX_K = ("attributes K", KS, k_src, [4.0 ** -K for K in KS],
         "attributes K (coverage " + ", ".join(f"{12 / 4 ** K:.0%}" for K in KS) + ")")


KN = {2: 12, 3: 48, 4: 192}
COV_N = ("values n", NS, lambda n, sn, gd: F.std(sn, n, gd, S50), [1 / n ** 2 for n in NS],
         "values n (training pairs " + ", ".join(str(F.N75[n]) for n in NS) + ")")
COV_K = ("attributes K", KS, lambda K, sn, gd: F.k_src(K, KN[K], sn, gd), [4.0 ** -K for K in KS],
         "attributes K (training items " + ", ".join(str(KN[K]) for K in KS) + ")")


# 付録 RQ2 網羅率 75% 版の図（左右 2 つの半分）
def fig2(name, halves, hfrac, out_dir):
    H = 17 * CM * hfrac
    bot = 0.14 * 0.50 / hfrac
    with plt.rc_context(RC):
        fig, axes = plt.subplots(2, 6, figsize=(17 * CM, H), sharey=True)
        for h, (title, xs, src, chance, xlabel) in enumerate(halves):
            F.rq2_lines(axes[:, 3 * h:3 * h + 3], xs, src, chance, [str(x) for x in xs], "", f"{name}[{title}]")
            if h:
                for i in (0, 1):
                    axes[i, 3].spines["left"].set_linewidth(2.0)
        axes[0, 0].set_ylabel("Seen accuracy")
        axes[1, 0].set_ylabel("Unseen accuracy")
        top = 1 - 0.05 * 0.50 / hfrac
        fig.tight_layout(rect=(0, bot, 1, top), w_pad=0.4)
        for h, (title, *_, xlabel) in enumerate(halves):
            x0, x1 = axes[0, 3 * h].get_position().x0, axes[0, 3 * h + 2].get_position().x1
            fig.text((x0 + x1) / 2, 1 - 0.03 * 0.50 / hfrac, title, ha="center", va="bottom", fontweight="bold")
            fig.text((x0 + x1) / 2, bot - 0.005, xlabel, ha="center", va="top")
        fig.legend(handles=sender_handles(), loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 0.0),
                   handlelength=2.2, columnspacing=1.0)
        fig.savefig(f"{out_dir}/{name}.png", dpi=300, bbox_inches="tight", pad_inches=0.02)
        plt.close(fig)


# 図4 RQ2 学習 12 通り固定
def rq2_main(out_dir, name="rq2_fixed12_main", halves=(FIX_N, FIX_K), nds=ND4, hfrac=0.50):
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
        fig.savefig(f"{out_dir}/{name}.png", dpi=300, bbox_inches="tight", pad_inches=0.02)
        plt.close(fig)


# 相図のレベル（学習 12 通り、L4 = 未知 > 1/n）
def level12(seen, unseen, n):
    k = int(round(seen * 12))
    if k >= 2:
        return 4 if unseen > 1 / n else 3
    return 1 if k == 0 else 2


LEGEND12 = (((1, "L1  seen < 1/12"), (2, "L2  seen = 1/12"), (3, "L3  seen > 1/12"), (4, "L4  L3 + unseen > 1/n")))


# 付録 相図の学習 12 通り版
def phase(out_dir):
    grid = {}
    for sn in ORDER:
        for n in NS:
            for nd in DS:
                rs = list(runs(n_src(n, sn, nd + 1)).values())
                se, un = [r["seen"]["both"] for r in rs], [r["unseen"]["both"] for r in rs]
                grid[(sn, n, nd)] = (float(np.mean(se)) if rs else np.nan, float(np.mean(un)) if rs else np.nan,
                                     maj([level12(a, b, n) for a, b in zip(se, un)]) if rs else 0)
    F.draw_phase(grid, LEGEND12, out_dir, "rq1_phase_3_fixed12", "rq1_phase_all_fixed12")


# 入口：図4（d = 0–4）、付録の RQ2 網羅率 75% 版と相図 12 通り版
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="Graph/build/allornothing/fixed12")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rq2_main(a.out, "rq2_fixed12_main_d04", nds=(0, 1, 2, 3, 4), hfrac=0.47)
    fig2("rq2_cov75_appendix", [COV_N, COV_K], 0.50, a.out)
    phase(a.out)


if __name__ == "__main__":
    main()
