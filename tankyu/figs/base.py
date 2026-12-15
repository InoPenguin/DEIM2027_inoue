import argparse
import json
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy.stats as st
import torch
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from tankyu.toy.grids import N75, cond_name
from tankyu.toy.models import make_sender

NEW, OUT = "results/toy", None
ORDER = ("gru", "gru1", "linear", "spec", "orth")
GN = {"gru": "gru", "gru1": "gru1", "linear": "lin_nofb", "spec": "spec_nofb", "orth": "orth_nofb"}
NS = (4, 5, 6, 7)
S50, S10 = range(1, 51), range(1, 11)
LABEL = {"gru": "GRU", "linear": "Linear", "spec": "Non-expansive linear", "orth": "Orthogonal",
         "gru1": "GRU (input once)"}
TITLE = {"gru": "GRU Sender", "gru1": "GRU Sender (input once)", "linear": "Linear Sender",
         "spec": "Non-expansive linear Sender", "orth": "Orthogonal Sender"}
COLOR = {"gru": "#7a7a7a", "linear": "#e69f00", "spec": "#009e73", "orth": "#0072b2", "gru1": "#7a7a7a"}
MARKER = {"gru": "o", "linear": "^", "spec": "s", "orth": "D", "gru1": "v"}
LS = {"gru1": (0, (3, 2))}
LVCOL = ListedColormap(["#d9d9d9", "#fde0c5", "#9ecae1", "#3182bd"])
BSTYLE = {1: "-", 2: (0, (5, 2.5)), 3: (0, (1.2, 1.6))}
RANDOM_COS = math.gamma(32) / (math.sqrt(math.pi) * math.gamma(32.5))
CHANCE = float(np.mean([1 / n ** 2 for n in NS]))
CM = 1 / 2.54
RC = {"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "xtick.labelsize": 9, "ytick.labelsize": 9,
      "legend.fontsize": 9, "font.family": "DejaVu Sans"}
LOG = []


# json を読む（無ければ None）
def load(p):
    return json.load(open(p)) if os.path.exists(p) else None


# 保存したモデルから Sender を作り直す
def load_sender(pt):
    ck = torch.load(pt, map_location="cpu", weights_only=False)
    a = ck["args"]
    snd = make_sender(a["sender"], a["n_attr"] * a["n"], a["n"], a["hidden"])
    snd.load_state_dict(ck["sender"])
    snd.eval()
    return snd


# 試行の半数以上が達したレベル
def maj(lv):
    L = 1
    for X in (2, 3, 4):
        if np.mean(np.array(lv) >= X) >= .5:
            L = X
    return L


# ログに出力（values.txt に残す）
def out(s=""):
    print(s)
    LOG.append(s)


# グリッド・条件・ゲームの d・シードから結果ファイルの場所
def pn(grid, cond, gd, seeds=S50):
    return {s: f"{NEW}/{grid}/{cond}/delay{gd}_seed{s}.json" for s in seeds}


# ゲームの d ごとのシード
def seeds_of(gd):
    return S50 if gd <= 4 else S10


# 網羅率 75% の条件名
def c75(n, sn):
    return cond_name(n, 2, N75[n], GN[sn])


# 両者逐次・網羅率 75% の結果ファイル
def std(sn, n, gd, seeds=None, reward="all"):
    if reward == "partial":
        g = "c75_part_d14" if gd <= 4 else "c75_part_d58"
    else:
        g = "c75_seq_d13" if gd <= 3 else ("c75_seq_d4" if gd == 4 else "c75_seq_d58")
    return pn(g, c75(n, sn), gd, seeds or seeds_of(gd))


# 両者逐次・網羅率 75% の結果ファイル（reset=True なら Receiver reset あり）
def cond(sn, n, gd, reset=False):
    return pn("c75_rr_seq", "rr_" + c75(n, sn), gd) if reset else std(sn, n, gd)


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


# 図を PNG（300 dpi）で保存
def save_to(fig, out_dir, name):
    fig.savefig(f"{out_dir}/{name}.png", dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(f"  -> {out_dir}/{name}.png", flush=True)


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


# 凡例を図の下に置く
def legend_below(fig, handles, ncol, bottom):
    fig.tight_layout(rect=(0, bottom, 1, 1))
    fig.legend(handles=handles, loc="lower center", ncol=ncol, frameon=False, bbox_to_anchor=(0.5, 0.0),
               handlelength=2.0, columnspacing=1.0)


# 相図のレベルの境界線
def draw_boundaries(ax, L):
    for X in (1, 2, 3):
        up = L >= X + 1
        for i in range(L.shape[0]):
            for j in range(L.shape[1]):
                if j + 1 < L.shape[1] and up[i, j] != up[i, j + 1]:
                    ax.plot([j + .5, j + .5], [i - .5, i + .5], color="#d62728", ls=BSTYLE[X], lw=2.0, solid_capstyle="butt")
                if i + 1 < L.shape[0] and up[i, j] != up[i + 1, j]:
                    ax.plot([j - .5, j + .5], [i + .5, i + .5], color="#d62728", ls=BSTYLE[X], lw=2.0, solid_capstyle="butt")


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
    draw_boundaries(ax, L)
    ax.set_xticks(range(8), list(DS))
    ax.set_yticks(range(len(NS)), NS)
    ax.set_xlabel("delay d")
    ax.set_title(TITLE[sn], fontsize=9, fontweight="bold")


# 相図を描く（GRU・線形・直交の 3 パネル版と、Sender 5 種版）
def draw_phase(grid, labels, out_dir, name3, nameall):
    legend = [Patch(color=LVCOL(x - 1), label=lab) for x, lab in labels]
    legend += [Line2D([], [], color="#d62728", ls=BSTYLE[x], lw=2.0, label=lab) for x, lab in
               ((1, "L1 | L2"), (2, "L2 | L3"), (3, "L3 | L4"))]
    with plt.rc_context(RC):
        w = 17 * CM
        fig, axes = plt.subplots(1, 3, figsize=(w, w * 0.40), sharey=True)
        for ax, sn in zip(axes, ("gru", "linear", "orth")):
            phase_panel(ax, grid, sn, 7)
        axes[0].set_ylabel("recipe types n")
        fig.tight_layout(rect=(0, 0.17, 1, 1), w_pad=0.6)
        fig.legend(handles=legend, loc="lower center", ncol=4, frameon=False, handlelength=1.8, columnspacing=1.0,
                   bbox_to_anchor=(.5, 0.0))
        save_to(fig, out_dir, name3)
        fig, axes = plt.subplots(2, 3, figsize=(w, w * 0.80))
        for k, sn in enumerate(ORDER):
            phase_panel(axes.flat[k], grid, sn, 7)
            if k % 3 == 0:
                axes.flat[k].set_ylabel("recipe types n")
        axes.flat[-1].axis("off")
        fig.tight_layout()
        axes.flat[-1].legend(handles=legend, loc="center", ncol=1, frameon=False, handlelength=1.8)
        save_to(fig, out_dir, nameall)


# 学習 12 通り固定で n を変える条件の結果ファイル
def n12_src(n, sn, gd):
    return pn("cov_n", f"covmp_n{n}k2N12_{GN[sn]}", gd)


# K を変える条件の結果ファイル
def k_src(K, N, sn, gd):
    if K == 2:
        return n12_src(4, sn, gd) if N == 12 else std(sn, 4, gd, S50)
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


GEO_S = ("linear", "spec", "orth")


# RQ3 幾何：属性の違いを表すベクトルの角度と大きさ（ステップごと）
def geometry(snd, n, steps):
    with torch.no_grad():
        W = snd.embed.weight.numpy().astype(np.float64)
        A = snd.A.weight.numpy().astype(np.float64)
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    D1 = np.stack([W[:, i] - W[:, j] for i, j in pairs], 1)
    D2 = np.stack([W[:, n + i] - W[:, n + j] for i, j in pairs], 1)
    cos, n1, n2 = [], [], []
    for _ in range(steps):
        a, b = np.linalg.norm(D1, axis=0), np.linalg.norm(D2, axis=0)
        cos.append(float(np.abs((D1 / a).T @ (D2 / b)).mean()))
        n1.append(float(a.mean()))
        n2.append(float(b.mean()))
        D1, D2 = A @ D1, A @ D2
    return dict(cos=cos, norm_ing=n1, norm_goal=n2)


# RQ3 幾何の試行ごとの値（保存したモデルから計算）
def geometry_runs():
    R, miss = [], []
    for sn in GEO_S:
        for n in (4, 5):
            for nd in (0, 1, 2):
                for s, p in std(sn, n, nd + 1, S50).items():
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


# 図6 の元データ：RQ3 幾何の試行ごとの値を rq3_geometry_runs.json に書く（図は allornothing.py が描く）
def rq3_geometry():
    out("\n" + "=" * 100)
    out("rq3_geometry_runs.json: succeeded runs (seen >= .9), n = 4, 5, seeds 1-50, saved models of the c75 runs")
    R, miss, _ = geometry_runs()
    out(f"  runs with a model {len(R)}; succeeded runs without a model {len(miss)}")
    json.dump(R, open(f"{OUT}/rq3_geometry_runs.json", "w"))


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
def tables():
    T = ["# 表の数値（網羅率 75%）", "",
         "K=2、n=4,5,6,7、学習に使う組み合わせ 12 / 19 / 27 / 37 通り（網羅率 75%、"
         "シードごと）。成功 = 既知の正解率 ≥ 0.9。未知 = 訓練にない組み合わせで両属性とも正解した割合（greedy）。SD は ddof=1。"
         "作成：`tankyu/figs/base.py`。", ""]
    T += ["## 表2：d=0 における既知・未知の正解率", "",
          "両者逐次、シード 1–50（各セル50試行）。平均 ± SD。", "",
          "| n | Sender | 既知 | 未知 | 成功 / 試行 |", "|---|---|---|---|---|"]
    for n in NS:
        for sn in ORDER:
            rs = runs(std(sn, n, 1, S50))
            se, un = vals(rs, "seen"), vals(rs, "unseen")
            T.append(f"| {n} | {JA[sn]} | {mssd(se)} | {mssd(un)} | {int((se >= .9).sum())} / {len(rs)} |")
    T += ["", "## 表3：d=0 における成功試行の記号列の構造", "",
          "両者逐次、n=4–7 をまとめて、シード 1–50 の成功試行。位置プローブは未知の組み合わせでの正解率（素材・ゴールそれぞれ、"
          "偶然 1/n）。交互作用率 = 加法モデルで説明できない分散の割合。平均 ± SD。", "",
          "| Sender | 成功試行（n=4/5/6/7） | topsim | 位置プローブ 素材 | 位置プローブ ゴール | 交互作用率 |",
          "|---|---|---|---|---|---|"]
    for sn in ORDER:
        ok = [(n, r) for n in NS for r in runs(std(sn, n, 1, S50)).values() if r["seen"]["both"] >= .9]
        by = "/".join(str(sum(x[0] == n for x in ok)) for n in NS)
        T.append(f"| {JA[sn]} | {len(ok)}（{by}） | {struct_row([r for _, r in ok])} |")
    T += ["", "## 表4：最適化手法の比較（d=0）", "",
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
    T += ["", "## 表5：遷移行列の制約の比較（d=0〜2、n=4–7 の12条件、シード 1–50）", "",
          "両者逐次、各条件50試行。未知は全試行の平均 ± SD。", "",
          "| Sender | d | 成功 / 試行 | 未知（全試行） | 成功試行の未知 |", "|---|---|---|---|---|"]
    for sn in ORDER:
        for nd in (0, 1, 2, "all"):
            nds = (0, 1, 2) if nd == "all" else (nd,)
            rs = [r for n in NS for x in nds for r in runs(std(sn, n, x + 1, S50)).values()]
            se = np.array([r["seen"]["both"] for r in rs])
            un = np.array([r["unseen"]["both"] for r in rs])
            T.append(f"| {JA[sn]} | {'0–2 まとめ' if nd == 'all' else nd} | {int((se >= .9).sum())} / {len(rs)} | "
                     f"{mssd(un)} | {mssd(un[se >= .9])} |")
    T += ["", "## 記号列の構造を d ごとに", "",
          "両者逐次、n=4–7 をまとめて、シード 1–50 の成功試行。平均 ± SD。", "",
          "| d | Sender | 成功試行（n=4/5/6/7） | topsim | 位置プローブ 素材 | 位置プローブ ゴール | 交互作用率 |",
          "|---|---|---|---|---|---|---|"]
    for nd in (0, 1, 2):
        for sn in ORDER:
            ok = [(n, r) for n in NS for r in runs(std(sn, n, nd + 1, S50)).values() if r["seen"]["both"] >= .9]
            by = "/".join(str(sum(x[0] == n for x in ok)) for n in NS)
            T.append(f"| {nd} | {JA[sn]} | {len(ok)}（{by}） | {struct_row([r for _, r in ok])} |")
    open(f"{OUT}/tables.md", "w").write("\n".join(T) + "\n")
    out("  -> tables.md")


# 入口（--only で作るものを選ぶ）
def main():
    global NEW, OUT
    p = argparse.ArgumentParser()
    p.add_argument("--new", default="results/toy")
    p.add_argument("--out", default="Graph/build/base")
    p.add_argument("--only", default="", help="comma-separated parts: geometry,tables")
    a = p.parse_args()
    NEW = a.new.rstrip("/")
    OUT = a.out
    os.makedirs(OUT, exist_ok=True)
    only = set(filter(None, a.only.split(",")))
    want = lambda k: not only or k in only
    if want("geometry"):
        rq3_geometry()
    if want("tables"):
        tables()
    open(f"{OUT}/values{'_' + '_'.join(sorted(only)) if only else ''}.txt", "w").write("\n".join(LOG) + "\n")


if __name__ == "__main__":
    main()
