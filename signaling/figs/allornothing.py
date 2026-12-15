import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

import signaling.figs.base as F
from signaling.figs.base import (CM, COLOR, LABEL, LS, MARKER, NS, ORDER, RC, S10, S50, bar_ax, bar_kw,
                                  c75, ci, cond, inter_of, legend_below, out, pn, pooled, probe_of, runs,
                                  sender_handles, std, style_ax, vals)

BASE_OUT = "Graph/build/base"
S11_50 = range(11, 51)
FEW = 3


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


# 入口：図6（RQ3 幾何）
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="Graph/build/allornothing")
    a = p.parse_args()
    F.OUT = a.out
    os.makedirs(a.out, exist_ok=True)
    rq3_geometry()


if __name__ == "__main__":
    main()
