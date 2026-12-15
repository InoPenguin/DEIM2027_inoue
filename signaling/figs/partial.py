import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

import signaling.figs.rq2_fixed12 as X
import signaling.figs.base as F
import signaling.figs.allornothing as V
from signaling.figs.base import load, load_sender, maj
from signaling.toy.grids import cond_name
from signaling.figs.base import CM, COLOR, LABEL, LS, MARKER, NS, ORDER, RC, S10, S50, c75, ci, pn, runs, vals
from signaling.figs.phase import LEGEND, level_1n

DS = tuple(range(8))
ND4 = (0, 1, 2, 3)
OUT = None


# 部分報酬・両者逐次の結果ファイル
def part(sn, n, gd):
    if gd <= 4:
        return pn("c75_part_d14", c75(n, sn), gd, S50)
    return {**pn("c75_part_d58", c75(n, sn), gd, S10), **pn("c75_part_d58b", c75(n, sn), gd, V.S11_50)}


# 全か無か・両者逐次の結果ファイル
def allr(sn, n, gd):
    return V.std20(sn, n, gd)


# 部分報酬・Receiver reset の結果ファイル
def part_rr(sn, n, gd):
    return pn("c75_part_rr_seq", c75(n, sn, True), gd, S50)


# n = 4–7 をまとめて読む
def pooled(src, sn, nd):
    return {(n, s): r for n in NS for s, r in runs(src(sn, n, nd + 1)).items()}


# 図を PNG で保存
def save(fig, name):
    fig.savefig(f"{OUT}/{name}.png", dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(f"  -> {name}.png", flush=True)



# 相図の各マスの値
def phase_cells(src, level):
    grid = {}
    for sn in ORDER:
        for n in NS:
            for nd in DS:
                rs = list(runs(src(n, sn, nd + 1)).values())
                se, un = [r["seen"]["both"] for r in rs], [r["unseen"]["both"] for r in rs]
                grid[(sn, n, nd)] = (float(np.mean(se)) if rs else np.nan, float(np.mean(un)) if rs else np.nan,
                                     maj([level(a, b, n) for a, b in zip(se, un)]) if rs else 0)
    return grid


# 図2 相図（部分報酬）
def phase():
    F.draw_phase(phase_cells(lambda n, sn, gd: part(sn, n, gd), level_1n), LEGEND, OUT,
                 "rq1_phase_3_1n_part", "rq1_phase_all_1n_part")


# 付録 相図の学習 12 通り版（部分報酬）
def phase12():
    F.draw_phase(phase_cells(n_src, X.level12), X.LEGEND12, OUT, "rq1_phase_3_fixed12_part", "rq1_phase_all_fixed12_part")


# 図3 部分報酬のもとでの Receiver reset
def reward_reset():
    with plt.rc_context(RC):
        w = 10 * CM
        fig, Rr = plt.subplots(2, 1, figsize=(w, w * 0.95), sharex=True)
        for k, sn in enumerate(ORDER):
            off = (k - 2) * 0.05
            for src, solid in ((part, False), (part_rr, True)):
                D = [pooled(src, sn, nd) for nd in ND4]
                for i, key in enumerate(("seen", "unseen")):
                    mh = [ci(vals(r, key)) for r in D]
                    Rr[i].errorbar(np.array(ND4) + off, [m for m, _ in mh], [h for _, h in mh], color=COLOR[sn],
                                   marker=MARKER[sn], ms=3.2, lw=1.2, ls="-" if solid else "--", capsize=1.3,
                                   elinewidth=0.6, mfc=COLOR[sn] if solid else "white")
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


# 同じ (n, シード) どうしの差
def paired(a, b, f):
    return np.array([f(a[k]) - f(b[k]) for k in sorted(set(a) & set(b))])


# 付録 Receiver reset の効果（同じ (n, シード) どうしの差）
def reset_diff():
    P = {(sn, src.__name__, nd): pooled(src, sn, nd) for sn in ORDER for src in (part, part_rr) for nd in ND4}
    with plt.rc_context(RC):
        w = 10 * CM
        fig, ax2 = plt.subplots(2, 1, figsize=(w, w * 0.95), sharex=True)
        for k, sn in enumerate(ORDER):
            off = (k - 2) * 0.06
            for i, key in enumerate(("seen", "unseen")):
                ds = [paired(P[(sn, "part_rr", nd)], P[(sn, "part", nd)], lambda r: r[key]["both"]) for nd in ND4]
                mh = [ci(d) for d in ds]
                ax2[i].errorbar(np.array(ND4) + off, [m for m, _ in mh], [h for _, h in mh], color=COLOR[sn],
                                marker=MARKER[sn], ms=3.2, lw=1.2, ls=LS.get(sn, "-"), capsize=1.3, elinewidth=0.6)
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


# 学習 12 通り固定で n を変える条件の結果ファイル（部分報酬）
def n_src(n, sn, gd):
    if n == 4:
        return part(sn, 4, gd)
    if gd <= 3:
        return pn("cov_n_part", cond_name(n, 2, 12, sn), gd)
    return pn("f12_part_d45" if gd <= 5 else "f12_part_d68", cond_name(n, 2, 12, sn), gd)


# 学習 12 通り固定で K を変える条件の結果ファイル（部分報酬）
def k_src(K, sn, gd):
    if K == 2:
        return n_src(4, sn, gd)
    return pn("cov_k_part" if gd <= 3 else "f12_part_d45", cond_name(4, K, 12, sn), gd)


ND5 = (0, 1, 2, 3, 4)
FIX_N = ("values n", NS, n_src, [1 / n ** 2 for n in NS], X.FIX_N[4])
FIX_K = ("attributes K", X.KS, k_src, [4.0 ** -K for K in X.KS], X.FIX_K[4])


# 図4 RQ2（部分報酬）
def rq2():
    X.rq2_main(OUT, "rq2_fixed12_main_part", (FIX_N, FIX_K), ND5, 0.47)
    X.rq2_main(OUT, "rq2_fixed12_n_part", (FIX_N,), ND5, 0.50)
    X.rq2_main(OUT, "rq2_fixed12_k_part", (FIX_K,), ND5, 0.50)


# 成功試行（既知 ≥ 0.9）だけを集める
def succeeded(sn, nd=0, src=None):
    return {k: r for k, r in pooled(src or part, sn, nd).items() if r["seen"]["both"] >= .9}


# 図5 位置プローブと交互作用率
def probe(src=None, name="rq3_probe_seq_part"):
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
                ax.text(k, 1.02, f"{len(ok)} run{'' if len(ok) == 1 else 's'}", ha="center", va="bottom", fontsize=6.5)
            ax.set_title(lab.replace("\n", " "), fontsize=9)
            F.bar_ax(ax)
            ax.set_ylim(0, 1.12)
            ax.set_xticks(range(5), ["GRU", "GRU\n(input\nonce)", "Linear", "Non-\nexpans.\nlinear", "Ortho-\ngonal"],
                          fontsize=7)
        fig.tight_layout(rect=(0, 0.1 if few else 0, 1, 1), w_pad=0.6)
        if few:
            hs = [Patch(facecolor="white", edgecolor="#444444", hatch="////", lw=0.6, label=f"< {V.FEW} succeeded runs")]
            fig.legend(handles=hs, loc="lower center", frameon=False, bbox_to_anchor=(0.5, 0.0), fontsize=8)
        save(fig, name)


# RQ3 幾何の試行ごとの値（部分報酬の成功試行のモデルから計算）
def geometry_runs():
    R = []
    for sn in F.GEO_S:
        for n in (4, 5):
            for nd in ND4:
                for s, p in part(sn, n, nd + 1).items():
                    r = load(p)
                    if r is None or r["seen"]["both"] < 0.9:
                        continue
                    g = F.geometry(load_sender(p[:-5] + ".pt"), n, 2 * (nd + 1))
                    R.append(dict(sender=sn, n=n, nd=nd, seed=s, unseen=r["unseen"]["both"], **g))
    return R


# 図6 RQ3 幾何（部分報酬）
def geometry():
    R, rcos = geometry_runs(), F.RANDOM_COS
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


PARTS = {"phase": phase, "reset": reward_reset, "rq2": rq2, "probe": probe, "geometry": geometry,
         "phase12": phase12, "reset_diff": reset_diff, "probe_all": lambda: probe(allr, "rq3_probe_seq")}
DEFAULT = ["phase", "reset", "rq2", "probe", "geometry"]


# 入口（--only で描く図を選ぶ）
def main():
    global OUT
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="Graph/build/partial")
    p.add_argument("--only", default="", help="comma separated: " + ",".join(PARTS))
    a = p.parse_args()
    OUT = a.out
    os.makedirs(OUT, exist_ok=True)
    for k in [k for k in a.only.split(",") if k] or DEFAULT:
        PARTS[k]()


if __name__ == "__main__":
    main()
