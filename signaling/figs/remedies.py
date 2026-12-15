import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

import signaling.figs.base as F
from signaling.figs.base import CM, COLOR, LABEL, LS, MARKER, NS, ORDER, RC, ci, cond, pooled, std, runs, vals

ND = (0, 1, 2, 3)


# Sender・d ごとに n = 4–7 をまとめて読む（両者逐次、reset=True なら Receiver reset あり）
def P(sn, nd, reset=False):
    return pooled(lambda n: cond(sn, n, nd + 1, reset=reset))


# 図3 RQ1 対策（Receiver reset と部分報酬）
def remedies_v2(out_dir):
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
                D = [P(sn, nd, rst) for nd in ND]
                for i, key in enumerate(("seen", "unseen")):
                    mh = [ci(vals(r, key)) for r in D]
                    off = (k - 2) * 0.05
                    Lf[i].errorbar(np.array(ND) + off, [m for m, _ in mh], [h for _, h in mh], color=COLOR[sn],
                                   marker=MARKER[sn], ms=3.5, lw=1.3, ls="-" if rst else "--", capsize=1.5,
                                   elinewidth=0.7, mfc=COLOR[sn] if rst else "white")
        for sn in ("gru", "orth"):
            for rew in ("all", "partial"):
                D = [{(n, s): r for n in NS for s, r in runs(std(sn, n, nd + 1, F.seeds_of(nd + 1), reward=rew)).items()} for nd in xs_r]
                for i, key in enumerate(("seen", "unseen")):
                    mh = [ci(vals(r, key)) for r in D]
                    off = -0.06 if sn == "gru" else 0.06
                    Rr[i].errorbar(np.array(xs_r) + off, [m for m, _ in mh], [h for _, h in mh], color=COLOR[sn],
                                   marker=MARKER[sn], ms=3.5, lw=1.3, ls="-" if rew == "partial" else "--",
                                   capsize=1.5, elinewidth=0.7, mfc=COLOR[sn] if rew == "partial" else "white")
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
        fig.legend(handles=hs, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.02),
                   handlelength=2.0, columnspacing=0.9)
        fig.subplots_adjust(left=0.08, right=0.99, top=0.93, bottom=0.25)
        fig.savefig(f"{out_dir}/rq1_remedies_v2.png", dpi=300, bbox_inches="tight", pad_inches=0.02)
        plt.close(fig)


# 入口
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="Graph/build/allornothing/remedies")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    remedies_v2(a.out)


if __name__ == "__main__":
    main()
