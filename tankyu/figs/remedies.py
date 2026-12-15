"""Receiver reset at d = 0-3 (rq1_remedies_v2) and paired (per-seed) differences between Senders (2026-12-03; reads
runs only, no training).

    python -m tankyu.figs.remedies [--out Graph/build/allornothing/paired]

Runs: both sequential, coverage 75 % (K = 2, n = 4-7, N = 12 / 19 / 27 / 37, B.3 split fixed by the seed), seeds 1-20.
  no reset    c75_seq_d13 / c75_seq_d4 (= rq1_action_space_delay_by_sender, both sequential)
  reset       c75_rr_seq (--receiver_reset_every 2500: Receiver and its Adam re-initialised after updates 2500, 5000,
              7500), game d 1-4 = new d 0-3, the same conditions and seeds as without reset
  partial     c75_part_d14 / c75_part_d58 (the right half of rq1_remedies, unchanged)
Pairs: a run is identified by (n, seed); two conditions are paired on the (n, seed) present in both. Same seed = same
training / evaluation split, so the difference removes the split's effect. Mean difference [95 % t interval] (pairs);
"†" = the interval contains 0. Writes rq1_remedies_v2.png / .pdf and paired.md.
"""
import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy.stats as st
from matplotlib.lines import Line2D

import tankyu.figs.base as F
import tankyu.figs.allornothing as V
from tankyu.figs.base import CM, COLOR, LABEL, LS, MARKER, NS, ORDER, RC, ci, cond, pooled, std, runs, vals

JA = V.JA
ND = (0, 1, 2, 3)
EN = {2: "Sender のみタプル", 3: "Receiver のみタプル", 4: "両者逐次"}


def P(e, sn, nd, reset=False):
    return pooled(lambda n: cond(e, sn, n, nd + 1, reset=reset))


def paired(a, b, f):
    keys = sorted(set(a) & set(b))
    d = np.array([f(a[k]) - f(b[k]) for k in keys])
    return d


def fmt(d):
    if len(d) == 0:
        return "–（0）"
    m, h = ci(d)
    lo, hi = m - h, m + h
    mark = " †" if lo <= 0 <= hi else ""
    return f"{m:+.3f} [{lo:+.3f}, {hi:+.3f}]（{len(d)}）{mark}"


def welch(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 2 or len(y) < 2:
        return "–"
    vx, vy = x.var(ddof=1) / len(x), y.var(ddof=1) / len(y)
    m = x.mean() - y.mean()
    se = np.sqrt(vx + vy)
    if se == 0:
        return f"{m:+.3f} [{m:+.3f}, {m:+.3f}]（{len(x)} / {len(y)}）" + (" †" if m == 0 else "")
    df = (vx + vy) ** 2 / (vx ** 2 / (len(x) - 1) + vy ** 2 / (len(y) - 1))
    h = st.t.ppf(0.975, df) * se
    return f"{m:+.3f} [{m - h:+.3f}, {m + h:+.3f}]（{len(x)} / {len(y)}）" + (" †" if m - h <= 0 <= m + h else "")


unseen = lambda r: r["unseen"]["both"]
seen = lambda r: r["seen"]["both"]


def remedies_v2(out_dir):
    T = ["## rq1_remedies_v2 の各点", "",
         "左：Receiver reset（両者逐次、n=4〜7 をまとめて）。平均 ± 95% 信頼区間の半幅（試行数）。", "",
         "| Sender | reset | 指標 | " + " | ".join(f"d={d}" for d in ND) + " |", "|---|---|---|" + "---|" * 4]
    xs_r = list(range(8))
    with plt.rc_context(RC):
        fig = plt.figure(figsize=(17 * CM, 17 * CM * 0.50))
        gs = fig.add_gridspec(2, 2, width_ratios=[1, 1.5], wspace=0.22, hspace=0.18)
        Lf = [fig.add_subplot(gs[0, 0])]
        Lf.append(fig.add_subplot(gs[1, 0], sharex=Lf[0]))
        Rr = [fig.add_subplot(gs[0, 1], sharey=Lf[0])]
        Rr.append(fig.add_subplot(gs[1, 1], sharex=Rr[0], sharey=Lf[1]))
        for k, sn in enumerate(ORDER):
            for rst in (False, True):
                D = [P(4, sn, nd, rst) for nd in ND]
                for i, key in enumerate(("seen", "unseen")):
                    mh = [ci(vals(r, key)) for r in D]
                    off = (k - 2) * 0.05
                    Lf[i].errorbar(np.array(ND) + off, [m for m, _ in mh], [h for _, h in mh], color=COLOR[sn],
                                   marker=MARKER[sn], ms=3.5, lw=1.3, ls="-" if rst else "--", capsize=1.5,
                                   elinewidth=0.7, mfc=COLOR[sn] if rst else "white")
                    T.append(f"| {JA[sn]} | {'あり' if rst else 'なし'} | {'既知' if key == 'seen' else '未知'} | "
                             + " | ".join(f"{m:.3f} ± {h:.3f}（{len(r)}）" for (m, h), r in zip(mh, D)) + " |")
        T += ["", "右：部分報酬（両者逐次、n=4〜7 をまとめて）。今の rq1_remedies の右と同じ。", "",
              "| Sender | 報酬 | 指標 | " + " | ".join(f"d={d}" for d in xs_r) + " |", "|---|---|---|" + "---|" * 8]
        for sn in ("gru", "orth"):
            for rew in ("all", "partial"):
                D = [{(n, s): r for n in NS for s, r in runs(std(sn, n, nd + 1, reward=rew)).items()} for nd in xs_r]
                for i, key in enumerate(("seen", "unseen")):
                    mh = [ci(vals(r, key)) for r in D]
                    off = -0.06 if sn == "gru" else 0.06
                    Rr[i].errorbar(np.array(xs_r) + off, [m for m, _ in mh], [h for _, h in mh], color=COLOR[sn],
                                   marker=MARKER[sn], ms=3.5, lw=1.3, ls="-" if rew == "partial" else "--",
                                   capsize=1.5, elinewidth=0.7, mfc=COLOR[sn] if rew == "partial" else "white")
                    T.append(f"| {JA[sn]} | {'部分報酬' if rew == 'partial' else '全か無か'} | "
                             f"{'既知' if key == 'seen' else '未知'} | "
                             + " | ".join(f"{m:.3f} ± {h:.3f}（{len(r)}）" for (m, h), r in zip(mh, D)) + " |")
        for axs, xs in ((Lf, ND), (Rr, xs_r)):
            for i in (0, 1):
                F.style_ax(axs[i])
                axs[i].set_xticks(xs)
                axs[i].set_xlim(-0.4, xs[-1] + 0.4)
                axs[i].set_ylim(-0.03, 1.03)
            plt.setp(axs[0].get_xticklabels(), visible=False)
            axs[1].set_xlabel("delay d")
        for i in (0, 1):
            plt.setp(Rr[i].get_yticklabels(), visible=False)
        Lf[0].set_ylabel("Seen accuracy")
        Lf[1].set_ylabel("Unseen accuracy")
        Lf[0].set_title("Receiver reset")
        Rr[0].set_title("Partial reward")
        hs = [Line2D([], [], color=COLOR[s], marker=MARKER[s], ms=3.5, lw=1.3, ls=LS.get(s, "-"), label=LABEL[s])
              for s in ORDER]
        hs += [Line2D([], [], color="#444444", ls="--", marker="o", mfc="white", ms=3.5, lw=1.3,
                      label="no reset / all-or-nothing"),
               Line2D([], [], color="#444444", ls="-", marker="o", ms=3.5, lw=1.3, label="with reset / partial reward")]
        # GRU (input once) keeps its dashed style in both; with reset = filled markers, no reset = open markers
        fig.legend(handles=hs, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.02),
                   handlelength=2.0, columnspacing=0.9)
        fig.subplots_adjust(left=0.08, right=0.99, top=0.93, bottom=0.25)
        for ext in ("png", "pdf"):
            fig.savefig(f"{out_dir}/rq1_remedies_v2.{ext}", bbox_inches="tight", pad_inches=0.02,
                        **(dict(dpi=300) if ext == "png" else {}))
        plt.close(fig)
    return T + [""]


def tables():
    L = ["## 1. 未知の正解率：Sender どうしの差（両者逐次、網羅率 75%、n=4〜7 をまとめて）", "",
         "| 差 | " + " | ".join(f"d={d}" for d in ND) + " |", "|---|" + "---|" * 4]
    for a, b in (("orth", "linear"), ("orth", "spec"), ("linear", "gru1"), ("gru1", "gru")):
        L.append(f"| {JA[a]} − {JA[b]} | " + " | ".join(fmt(paired(P(4, a, nd), P(4, b, nd), unseen)) for nd in ND) + " |")
    L += ["", "## 2. 未知の正解率：行動空間の差（d=0、n=4〜7 をまとめて、Sender ごと）", "",
          "| Sender | 両者逐次 − Receiver のみタプル | 両者逐次 − Sender のみタプル |", "|---|---|---|"]
    for sn in ORDER:
        L.append(f"| {JA[sn]} | {fmt(paired(P(4, sn, 0), P(3, sn, 0), unseen))} | "
                 f"{fmt(paired(P(4, sn, 0), P(2, sn, 0), unseen))} |")
    goal = lambda r: F.probe_of(r, "goal")
    L += ["", "## 3. 位置プローブ（ゴール、未知）：d=0、両者逐次、学習に成功した試行（既知 ≥ 0.9）", "",
          "対：両方とも成功した (n, シード)。2 群：それぞれ成功した試行すべて（Welch の t、試行数は 前 / 後）。", "",
          "| 差 | 対にした差 | 2 群の差 |", "|---|---|---|"]
    for a, b in (("orth", "linear"), ("orth", "spec")):
        A = {k: r for k, r in P(4, a, 0).items() if seen(r) >= .9}
        B = {k: r for k, r in P(4, b, 0).items() if seen(r) >= .9}
        L.append(f"| {JA[a]} − {JA[b]} | {fmt(paired(A, B, goal))} | "
                 f"{welch([goal(r) for r in A.values()], [goal(r) for r in B.values()])} |")
    L += ["", "## 4. Receiver reset の効果：reset あり − reset なし（両者逐次、n=4〜7 をまとめて）", ""]
    for key, f in (("未知", unseen), ("既知", seen)):
        L += [f"### {key}の正解率", "", "| Sender | " + " | ".join(f"d={d}" for d in ND) + " |", "|---|" + "---|" * 4]
        for sn in ORDER:
            L.append(f"| {JA[sn]} | " + " | ".join(fmt(paired(P(4, sn, nd, True), P(4, sn, nd), f)) for nd in ND) + " |")
        L.append("")
    return L


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="Graph/build/allornothing/remedies")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    md = ["# シードごとに対にした差と、遅延のある Receiver reset（2026-12-03）", "",
          "両者逐次（2 は他の行動空間も）、網羅率 75%（K=2、n=4〜7、学習 12 / 19 / 27 / 37 通り）、シード 1〜20、新しい d。"
          "対 = 同じ (n, シード)。同じシードなら学習と評価の分け方が同じです。値は「平均の差 [95% 信頼区間]（対の数）」、"
          "t 分布。**†** = 信頼区間が 0 をまたぐ。作成：`tankyu/figs/remedies.py`（`scripts/fig_paired.sh`、debug-g）。", "",
          "Receiver reset（d=1〜3 を含む）は c75_rr_seq（11/28 に game d 1〜4 = 新しい d 0〜3、シード 1〜20 で回したもの）。"
          "reset なしは c75_seq_d13 / c75_seq_d4（rq1_action_space_delay_by_sender の両者逐次と同じ試行）。", ""]
    md += tables()
    md += remedies_v2(a.out)
    open(f"{a.out}/paired.md", "w").write("\n".join(md) + "\n")
    print("\n".join(md), flush=True)


if __name__ == "__main__":
    main()
