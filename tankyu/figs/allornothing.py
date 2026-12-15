import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

import tankyu.figs.base as F
from tankyu.figs.base import (CM, COLOR, LABEL, LS, MARKER, NS, ORDER, RC, S10, S50, bar_ax, bar_kw,
                                  c75, ci, cond, inter_of, legend_below, out, pn, pooled, probe_of, runs,
                                  sender_handles, std, style_ax, vals)

BASE_OUT = "Graph/build/base"
S11_50 = range(11, 51)
JA = {"gru": "GRU", "gru1": "GRU（入力1回）", "linear": "線形", "spec": "非拡大線形", "orth": "直交"}
FEW = 3
T = []


# 図を PNG で保存
def save(fig, name):
    F.save_to(fig, F.OUT, name)


# 両者逐次の結果ファイル（ゲームの d = 5–8 は d58 と d58b を合わせる）
def std20(sn, n, gd):
    if gd <= 4:
        return std(sn, n, gd, S50)
    return {**pn("c75_seq_d58", c75(n, sn), gd, S10), **pn("c75_seq_d58b", c75(n, sn), gd, S11_50)}


METS = (("Ingredient\nprobe (unseen)", lambda r: probe_of(r, "ing")),
        ("Goal\nprobe (unseen)", lambda r: probe_of(r, "goal")),
        ("Interaction\nshare", inter_of))


# 位置プローブの棒1本（成功試行が少ないときはハッチング）
def probe_bar(ax, x, wid, v, kw, color):
    m, h = ci(v)
    few = len(v) < FEW
    if few:
        kw = dict(facecolor="white", edgecolor=color, hatch="////", lw=0.6)
    lo, hi = max(m - h, 0), min(m + h, 1)
    ax.bar(x, m, wid, **kw)
    if len(v) > 1:
        ax.errorbar(x, m, [[m - lo], [hi - m]], color="black", lw=0.7, capsize=1.2)
    return m, h


# 図6 RQ3 幾何（base.py の値から描く）
def rq3_geometry():
    out("\n" + "=" * 100)
    out(f"rq3_geometry (runs from {BASE_OUT}/rq3_geometry_runs.json); dotted = E|cos| of two independent uniformly "
        f"random directions in 64-d = Gamma(32) / (sqrt(pi) Gamma(32.5)) = {F.RANDOM_COS:.4f}")
    R = json.load(open(f"{BASE_OUT}/rq3_geometry_runs.json"))
    rnd = Line2D([], [], color="#444444", ls=":", lw=0.9, label="random directions")
    with plt.rc_context(RC):
        fig, (a, b) = plt.subplots(1, 2, figsize=(8 * CM, 8 * CM * 0.72))
        F.geo_panel(a, b, R, 2, F.RANDOM_COS)
        a.set_ylabel("|cos|")
        b.set_ylabel("norm")
        a.set_title("angle")
        b.set_title("magnitude")
        fig.tight_layout(rect=(0, 0.2, 1, 1), w_pad=0.6)
        fig.legend(handles=sender_handles(F.GEO_S) + [rnd], loc="lower center", ncol=2, frameon=False,
                   bbox_to_anchor=(0.5, 0.0), handlelength=1.8, columnspacing=0.8, fontsize=8)
        save(fig, "rq3_geometry")
        fig, axes = plt.subplots(2, 3, figsize=(17 * CM, 17 * CM * 0.52), sharey="row")
        for j, nd in enumerate((0, 1, 2)):
            F.geo_panel(axes[0, j], axes[1, j], R, nd, F.RANDOM_COS)
            axes[0, j].set_title(f"d = {nd}")
            axes[0, j].set_xlabel("")
        axes[0, 0].set_ylabel("|cos|")
        axes[1, 0].set_ylabel("norm")
        legend_below(fig, sender_handles(F.GEO_S) + [rnd], 4, 0.07)
        save(fig, "rq3_geometry_all_d")
    T.extend(["## 幾何の図（rq3_geometry / rq3_geometry_all_d）", "",
              "両者逐次、n=4,5 の成功試行、保存したモデルから計算。|cos| は試行の平均 ± SD、ノルムは試行の幾何平均"
              "（括弧は log10 の SD から求めた ±1 SD の範囲）。最後の時刻は t = 2(d+1) − 1。"
              f"点線（random directions）= {F.RANDOM_COS:.4f}。", "",
              "| d | Sender | 成功試行 | |cos| t=0 | |cos| 最後 | ノルム t=0 | ノルム 最後 |", "|---|---|---|---|---|---|---|"])
    for nd in (0, 1, 2):
        for sn in F.GEO_S:
            rs = [r for r in R if r["sender"] == sn and r["nd"] == nd]
            if not rs:
                continue
            cos = np.array([r["cos"] for r in rs])
            lg = np.log10(np.array([(np.array(r["norm_ing"]) + np.array(r["norm_goal"])) / 2 for r in rs]))
            sd = lambda x: x.std(ddof=1) if len(x) > 1 else 0.0

            def nm(c):
                g, s = lg[:, c].mean(), sd(lg[:, c])
                return f"{10 ** g:.2f}（{10 ** (g - s):.2f}–{10 ** (g + s):.2f}）"
            T.append(f"| {nd} | {JA[sn]} | {len(rs)} | {cos[:, 0].mean():.3f} ± {sd(cos[:, 0]):.3f} | "
                     f"{cos[:, -1].mean():.3f} ± {sd(cos[:, -1]):.3f}（t={cos.shape[1] - 1}） | {nm(0)} | {nm(-1)} |")
    T.append("")


# 平均 ± 95% 区間の表示
def mci(rs, key):
    m, h = ci(vals(rs, key))
    return f"{m:.3f} ± {h:.3f}"


# 表：RQ2 の各点
def numbers_rq2():
    T[len(T):] = ["## RQ2（rq2_n_combined、rq2_k_combined の各点）", "",
                  "両者逐次。平均 ± 95% 信頼区間の半幅。偶然の水準は 1/n^K。", ""]
    KN = {2: 12, 3: 48, 4: 192}
    parts = [("訓練データ12通りで固定、n=4–7（K=2）", "n", NS, lambda x, sn, gd: F.n12_src(x, sn, gd),
              lambda x: f"学習12（網羅率 {12 / x ** 2:.0%}）"),
             ("網羅率75%で固定、n=4–7（K=2）", "n", NS, lambda x, sn, gd: std(sn, x, gd, S50),
              lambda x: f"学習{F.N75[x]}（網羅率 {F.N75[x] / x ** 2:.0%}）"),
             ("訓練データ12個で固定、n=4、K=2–4", "K", (2, 3, 4), lambda x, sn, gd: F.k_src(x, 12, sn, gd),
              lambda x: f"学習12（網羅率 {12 / 4 ** x:.0%}）"),
             ("網羅率75%で固定、n=4、K=2–4", "K", (2, 3, 4), lambda x, sn, gd: F.k_src(x, KN[x], sn, gd),
              lambda x: f"学習{KN[x]}（網羅率 {KN[x] / 4 ** x:.0%}）")]
    for title, var, xs, src, lab in parts:
        T[len(T):] = [f"### {title}", "", f"| {var} | 学習の数 | Sender | 指標 | d=0 | d=1 | d=2 |", "|---|---|---|---|---|---|---|"]
        for x in xs:
            for sn in ORDER:
                D = [runs(src(x, sn, nd + 1)) for nd in range(3)]
                for key in ("seen", "unseen"):
                    T.append(f"| {x} | {lab(x)} | {JA[sn]} | {'既知' if key == 'seen' else '未知'} | "
                             + " | ".join(f"{mci(r, key)}（{len(r)}）" for r in D) + " |")
        T.append("")


# 入口：図6（RQ3 幾何）と表（tables.md）
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="Graph/build/allornothing")
    a = p.parse_args()
    F.OUT = a.out
    os.makedirs(a.out, exist_ok=True)
    numbers_rq2()
    rq3_geometry()
    head = ["# 表の数値（全か無か、網羅率 75%）", "",
            "K=2、n=4,5,6,7、学習に使う組み合わせ 12 / 19 / 27 / 37 通り（網羅率 75%）。"
            "成功 = 既知の正解率 ≥ 0.9。既知・未知はどちらも、すべての属性が正しい割合（greedy）。"
            "作成：`tankyu/figs/allornothing.py`。ほかの表は `Graph/build/base/tables.md`。", ""]
    open(f"{a.out}/tables.md", "w").write("\n".join(head + T) + "\n")
    open(f"{a.out}/values.txt", "w").write("\n".join(F.LOG) + "\n")


if __name__ == "__main__":
    main()
