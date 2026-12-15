"""v2 of the coverage-75 % paper figures (2026-11-29): fixes and the two combined figures; reads runs only.

    python -m tankyu.toy.figs_1128_v2 [--out .../Graph/revise_ver1]

Builds on tankyu/toy/figs_1128.py (same runs, colours, sizes). Changes:
  rq1_action_space_delay            "GRU Sender" in the title (values unchanged)
  rq1_action_space_delay_by_sender  taller, so the two y labels do not touch
  rq1_phase_2 / rq1_phase_all       20 runs in every cell: new d 0-3 c75_seq_d13 / d4 (seeds 1-20), new d 4-7
                                    c75_seq_d58 (seeds 1-10) + c75_seq_d58b (seeds 11-20)
  rq3_probe_action_space            95 % t interval (clipped to [0, 1]), succeeded-run count per bar, bars with < 3
                                    succeeded runs hatched and without an interval
  rq3_geometry(_all_d)              the dotted line in the legend ("random directions")
  rq1_remedies(_n5)                 new: Receiver reset (both sequential, new d 0) + partial reward (GRU, orthogonal)
  rq3_probe_compact                 new: one column (8 cm) version of rq3_probe_action_space
"""
import argparse
import json
import os
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

import tankyu.toy.figs_1128 as F
from tankyu.toy.figs_1128 import (CM, COLOR, EN, ECOL, EMK, LABEL, LS, MARKER, NS, ORDER, RC, S10, S20, bar_ax, bar_kw,
                                  c75, ci, cond, inter_of, legend_below, out, pn, pooled, probe_of, runs,
                                  sender_handles, std, style_ax, vals)

V1 = "Graph/paper_deim/figs_1128"
S1120 = range(11, 51)  # seeds 11-50 since 2026-12-10 (x50 grids)
JA = {"gru": "GRU", "gru1": "GRU（入力1回）", "linear": "線形", "spec": "非拡大線形", "orth": "直交"}
FEW = 3  # bars with fewer succeeded runs are hatched
T = []   # tables.md lines


PAPER7 = ("rq1_phase_2", "rq1_action_space_delay_by_sender", "rq1_remedies", "rq2_n_combined", "rq2_k_combined",
          "rq3_geometry", "rq3_probe_compact")
PDF_DIR = None  # PDFs of PAPER7 only (2026-11-29: revise_ver1 holds PNG only)


def save(fig, name):
    """PNG into OUT; for the seven paper figures also a PDF (TrueType embedded) into PDF_DIR"""
    fig.savefig(f"{F.OUT}/{name}.png", dpi=300, bbox_inches="tight", pad_inches=0.02)
    if PDF_DIR and name in PAPER7:
        fig.savefig(f"{PDF_DIR}/{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    out(f"  -> {name}.png")


F.save = save  # also used by the v1 functions called from here


def std20(sn, n, gd):
    """both sequential, 20 runs at every game d (d 5-8: seeds 1-10 of c75_seq_d58 + seeds 11-20 of c75_seq_d58b)"""
    if gd <= 4:
        return std(sn, n, gd, S20)
    return {**pn("c75_seq_d58", c75(n, sn), gd, S10), **pn("c75_seq_d58b", c75(n, sn), gd, S1120)}


# ---------------------------------------------------------------- 1.1 / 1.2
def rq1_action_space_delay():
    save0 = F.save

    def save_titled(fig, name):
        fig.suptitle("GRU Sender", fontweight="bold", y=1.02)
        save0(fig, name)
    F.save = save_titled
    try:
        F.rq1_action_space_delay()
    finally:
        F.save = save0


def rq1_action_space_delay_by_sender():
    out("\n" + "=" * 100)
    out("rq1_action_space_delay_by_sender: columns = five Senders, n = 4-7 pooled (80 runs per point), x = new d 0-3, "
        "mean ± 95% t")
    xs = [0, 1, 2, 3]
    with plt.rc_context(RC):
        fig, axes = plt.subplots(2, 5, figsize=(17 * CM, 17 * CM * 0.56), sharex=True, sharey=True)
        for j, sn in enumerate(ORDER):
            for e in (4, 2, 3):
                D = {nd: pooled(lambda n: cond(e, sn, n, nd + 1)) for nd in xs}
                out(f"  {sn:6s} {EN[e]:16s} " + " ".join(f"d{nd}: {vals(D[nd], 'seen').mean():.3f}/"
                                                         f"{vals(D[nd], 'unseen').mean():.3f} ({len(D[nd])})" for nd in xs))
                for i, key in enumerate(("seen", "unseen")):
                    mh = [ci(vals(D[nd], key)) for nd in xs]
                    axes[i, j].errorbar(xs, [m for m, _ in mh], [h for _, h in mh], color=ECOL[e], marker=EMK[e], ms=3.5,
                                        lw=1.3, capsize=1.5, label=EN[e])
            axes[0, j].set_title(LABEL[sn] if sn != "spec" else "Non-expansive\nlinear")
            axes[1, j].set_xlabel("delay d")
            for i in (0, 1):
                style_ax(axes[i, j])
                axes[i, j].set_xticks(xs)
        axes[0, 0].set_ylabel("Seen accuracy")
        axes[1, 0].set_ylabel("Unseen accuracy")
        h, _ = axes[0, 0].get_legend_handles_labels()
        fig.tight_layout(rect=(0, 0.08, 1, 1), h_pad=1.0)
        fig.legend(handles=h, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.0),
                   handlelength=2.0, columnspacing=1.0)
        save(fig, "rq1_action_space_delay_by_sender")


# ---------------------------------------------------------------- 1.3
def rq1_phase():
    out("\n" + "=" * 100)
    out("rq1_phase: rows n = 4-7, columns new d = 0-7 (game d 1-8), 20 runs in every cell (seeds 1-20); cell "
        "'seen/unseen L' = level reached by >= half of the runs; C = number of training pairs (12 / 19 / 27 / 37)")
    grid, short = {}, []
    for sn in ORDER:
        for n in NS:
            for nd in range(8):
                rs = list(runs(std20(sn, n, nd + 1)).values())
                if len(rs) < 20:
                    short.append(f"{sn} n{n} d{nd}: {len(rs)}")
                if not rs:
                    grid[(sn, n, nd)] = None
                    continue
                se, un = [r["seen"]["both"] for r in rs], [r["unseen"]["both"] for r in rs]
                grid[(sn, n, nd)] = (float(np.mean(se)), float(np.mean(un)),
                                     F.maj([F.level75(a, b, n) for a, b in zip(se, un)]), len(rs))
        out(f"  {sn}")
        for n in NS:
            out(f"    n={n}: " + "  ".join(f"{grid[(sn, n, d)][0]:.2f}/{grid[(sn, n, d)][1]:.2f} L{grid[(sn, n, d)][2]}"
                                          for d in range(8)))
    if short:
        out("  NOT drawn: cells with < 20 runs: " + "; ".join(short))
        return None
    T.extend(["## 相図の各セル（rq1_phase_2 / rq1_phase_all）", "",
              "両者逐次。各セル20試行（新しい d=0–3 はシード 1–20、d=4–7 はシード 1–10 と追加の 11–20）。"
              "値は既知 / 未知の平均と段階（半数以上の試行が達した段階）。", ""])
    for sn in ORDER:
        T[len(T):] = [f"### {JA[sn]}", "", "| n | " + " | ".join(f"d={d}" for d in range(8)) + " |",
              "|---|" + "---|" * 8]
        for n in NS:
            T.append(f"| {n} | " + " | ".join(f"{grid[(sn, n, d)][0]:.2f} / {grid[(sn, n, d)][1]:.2f}（L{grid[(sn, n, d)][2]}）"
                                             for d in range(8)) + " |")
        T.append("")
    g3 = {k: v[:3] for k, v in grid.items()}
    legend = [Patch(color=F.LVCOL(X - 1), label=lab) for X, lab in
              ((1, "L1  seen < 1/C"), (2, "L2  seen = 1/C"), (3, "L3  seen > 1/C"), (4, "L4  L3 + unseen ≥ .5"))]
    legend += [Line2D([], [], color="#d62728", ls=F.BSTYLE[X], lw=2.0, label=lab) for X, lab in
               ((1, "L1 | L2"), (2, "L2 | L3"), (3, "L3 | L4"))]
    with plt.rc_context(RC):
        w = 17 * CM
        fig, axes = plt.subplots(1, 2, figsize=(w, w * 0.40), sharey=True)
        for ax, sn in zip(axes, ("gru", "orth")):
            F.phase_panel(ax, g3, sn, 9)
        axes[0].set_ylabel("recipe types n")
        fig.tight_layout(rect=(0, 0.13, 1, 1))
        fig.legend(handles=legend, loc="lower center", ncol=4, frameon=False, handlelength=1.8, columnspacing=1.0,
                   bbox_to_anchor=(.5, 0.0))
        save(fig, "rq1_phase_2")
        fig, axes = plt.subplots(2, 3, figsize=(w, w * 0.80))
        for k, sn in enumerate(ORDER):
            F.phase_panel(axes.flat[k], g3, sn, 7)
            if k % 3 == 0:
                axes.flat[k].set_ylabel("recipe types n")
        axes.flat[-1].axis("off")
        fig.tight_layout()
        axes.flat[-1].legend(handles=legend, loc="center", ncol=1, frameon=False, handlelength=1.8)
        save(fig, "rq1_phase_all")
    return grid


# ---------------------------------------------------------------- 3.1
def remedies(name, ns):
    """left: Receiver reset, both sequential, new d 0, n = 4-7 pooled; right: partial reward, GRU + orthogonal,
    new d 0-7, n in ns pooled (seeds 1-20 at d 0-3, 1-10 at d 4-7 for both rewards: c75_part_d58 has seeds 1-10)"""
    out("\n" + "=" * 100)
    out(f"{name}: left Receiver reset (both sequential, new d 0, n = 4-7 pooled, 80 runs per bar); right partial reward "
        f"(n = {','.join(map(str, ns))} pooled; new d 0-3 seeds 1-20, 4-7 seeds 1-10, the same seeds for both rewards); "
        "mean ± 95% t")
    T.extend([f"## {name}", ""])
    xs = list(range(8))
    with plt.rc_context(RC):
        fig = plt.figure(figsize=(17 * CM, 17 * CM * 0.50))
        gs = fig.add_gridspec(2, 2, width_ratios=[1, 1.5], wspace=0.25, hspace=0.18)
        L = [fig.add_subplot(gs[0, 0])]
        L.append(fig.add_subplot(gs[1, 0], sharex=L[0]))
        Rr = [fig.add_subplot(gs[0, 1])]
        Rr.append(fig.add_subplot(gs[1, 1], sharex=Rr[0]))
        # left: reset
        w = 0.38
        T[len(T):] = ["左：Receiver reset（両者逐次、新しい d=0、n=4–7 をまとめて、各80試行）。平均 ± 95% 信頼区間の半幅。", "",
              "| Sender | 指標 | reset なし | reset あり |", "|---|---|---|---|"]
        for i, key in enumerate(("seen", "unseen")):
            ax = L[i]
            for k, sn in enumerate(ORDER):
                cells = []
                for rst, dx in ((False, -w / 2), (True, w / 2)):
                    rs = pooled(lambda n: cond(4, sn, n, 1, reset=rst))
                    m, h = ci(vals(rs, key))
                    ax.bar(k + dx, m, w * 0.95, yerr=h, capsize=1.2, error_kw=dict(lw=0.6), **bar_kw(sn, rst))
                    cells.append(f"{m:.3f} ± {h:.3f}（{len(rs)}）")
                T.append(f"| {JA[sn]} | {'既知' if key == 'seen' else '未知'} | {cells[0]} | {cells[1]} |")
            ax.axhline(F.CHANCE, color="black", ls="--", lw=0.8)
            bar_ax(ax)
            ax.set_xticks([])
        L[0].set_ylabel("Seen accuracy")
        L[1].set_ylabel("Unseen accuracy")
        L[0].set_title("Receiver reset (d = 0)")
        plt.setp(L[0].get_xticklabels(), visible=False)
        # right: partial reward
        T[len(T):] = ["", f"右：部分報酬（両者逐次、n={','.join(map(str, ns))} をまとめて）。値は平均 ± 95% 信頼区間の半幅（試行数）。", "",
              "| Sender | 報酬 | 指標 | " + " | ".join(f"d={d}" for d in xs) + " |", "|---|---|---|" + "---|" * 8]
        for sn in ("gru", "orth"):
            for rew, ls in (("all", "--"), ("partial", "-")):
                for i, key in enumerate(("seen", "unseen")):
                    D = [{(n, s): r for n in ns for s, r in runs(std(sn, n, nd + 1, reward=rew)).items()} for nd in xs]
                    mh = [ci(vals(r, key)) for r in D]
                    off = -0.06 if sn == "gru" else 0.06
                    Rr[i].errorbar(np.array(xs) + off, [m for m, _ in mh], [h for _, h in mh], color=COLOR[sn],
                                   marker=MARKER[sn], ms=3.5, lw=1.3, ls=ls, capsize=1.5, elinewidth=0.7,
                                   mfc=COLOR[sn] if rew == "partial" else "white")
                    T.append(f"| {JA[sn]} | {'部分報酬' if rew == 'partial' else '全か無か'} | "
                             f"{'既知' if key == 'seen' else '未知'} | "
                             + " | ".join(f"{m:.3f} ± {h:.3f}（{len(r)}）" for (m, h), r in zip(mh, D)) + " |")
        for i in (0, 1):
            style_ax(Rr[i])
            Rr[i].set_xticks(xs)
            Rr[i].set_xlim(-0.4, 7.4)
        plt.setp(Rr[0].get_xticklabels(), visible=False)
        Rr[1].set_xlabel("delay d")
        Rr[0].set_title("Partial reward" + ("" if len(ns) == 4 else f" (n = {ns[0]})"))
        hs = [Patch(label=LABEL[s], **bar_kw(s)) for s in ORDER] + \
             [Patch(facecolor="white", edgecolor="#444444", hatch="////", lw=0.8, label="no reset"),
              Patch(color="#444444", label="with reset"),
              Line2D([], [], color="#444444", ls="--", marker="o", mfc="white", ms=3.5, lw=1.3, label="all-or-nothing"),
              Line2D([], [], color="#444444", ls="-", marker="o", ms=3.5, lw=1.3, label="partial reward")]
        fig.legend(handles=hs, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.02),
                   handlelength=1.8, columnspacing=0.9)
        fig.subplots_adjust(left=0.08, right=0.99, top=0.93, bottom=0.25)
        save(fig, name)
    T.append("")


# ---------------------------------------------------------------- 1.5 / 1.6 / 3.2
METS = (("Ingredient\nprobe (unseen)", lambda r: probe_of(r, "ing")),
        ("Goal\nprobe (unseen)", lambda r: probe_of(r, "goal")),
        ("Interaction\nshare", inter_of))


def succeeded(e, sn):
    return [r for r in pooled(lambda n: cond(e, sn, n, 1)).values() if r["seen"]["both"] >= .9]


def probe_bar(ax, x, wid, v, kw, color):
    """mean bar; 95% t interval clipped to [0, 1]; < FEW runs: hatched outline, no interval if 1 run"""
    m, h = ci(v)
    few = len(v) < FEW
    if few:
        kw = dict(facecolor="white", edgecolor=color, hatch="////", lw=0.6)
    lo, hi = max(m - h, 0), min(m + h, 1)
    ax.bar(x, m, wid, **kw)
    if len(v) > 1:
        ax.errorbar(x, m, [[m - lo], [hi - m]], color="black", lw=0.7, capsize=1.2)
    return m, h


def rq3_probe_action_space():
    out("\n" + "=" * 100)
    out("rq3_probe_action_space: new d = 0, succeeded runs (seen >= .9), n = 4-7 pooled, seeds 1-20; mean ± 95% t "
        f"(clipped to [0, 1]); hatched = fewer than {FEW} succeeded runs; n = succeeded runs (bottom panel)")
    with plt.rc_context(RC):
        fig, axes = plt.subplots(3, 1, figsize=(17 * CM, 17 * CM * 0.66), sharex=True)
        for i, (lab, f) in enumerate(METS):
            ax = axes[i]
            for x, e in enumerate(EN):
                for k, sn in enumerate(ORDER):
                    ok = succeeded(e, sn)
                    v = np.array([f(r) for r in ok])
                    if len(v):
                        probe_bar(ax, x + (k - 2) * 0.16, 0.16 * 0.92, v, bar_kw(sn), COLOR[sn])
                    if i == len(METS) - 1:
                        ax.text(x + (k - 2) * 0.16, 0.30, f"n={len(ok)}", ha="center",
                                va="bottom", fontsize=6.5)
            ax.set_ylabel(lab)
            bar_ax(ax)
            ax.set_ylim(0, 1.08)
        axes[-1].set_xticks(range(3), list(EN.values()))
        hs = F.bar_handles() + [Patch(facecolor="white", edgecolor="#444444", hatch="////", lw=0.6,
                                      label=f"< {FEW} succeeded runs")]
        legend_below(fig, hs, 3, 0.09)
        save(fig, "rq3_probe_action_space")


CSH = {2: 0.35, 3: 0.65, 4: 1.0}  # condition -> colour strength (alpha)


def rq3_probe_compact():
    out("\n" + "=" * 100)
    out("rq3_probe_compact (8 cm): x = Senders, bars = three conditions (light = Sender tuple, middle = Receiver tuple, "
        "full = both sequential); new d = 0, succeeded runs, n = 4-7 pooled; mean ± 95% t (clipped); hatched = fewer "
        f"than {FEW} succeeded runs; numbers in the bottom panel = succeeded runs (out of 80)")
    T.extend(["## rq3_probe_compact（rq3_probe_action_space と同じ値）", "",
              "新しい d=0、n=4–7 をまとめて、シード 1–20 の成功試行（既知 ≥ 0.9）。平均 ± 95% 信頼区間の半幅（t 分布）。"
              f"成功試行が {FEW} 試行未満の棒はハッチング。", "",
              "| 条件 | Sender | 成功 / 試行 | 素材の位置プローブ（未知） | ゴールの位置プローブ（未知） | 交互作用率 |",
              "|---|---|---|---|---|---|"])
    wid = 0.27
    with plt.rc_context(RC):
        fig, axes = plt.subplots(3, 1, figsize=(8 * CM, 8 * CM * 1.25), sharex=True)
        for i, (lab, f) in enumerate(METS):
            ax = axes[i]
            for k, sn in enumerate(ORDER):
                for j, e in enumerate(EN):
                    ok = succeeded(e, sn)
                    v = np.array([f(r) for r in ok])
                    x = k + (j - 1) * wid
                    if len(v):
                        probe_bar(ax, x, wid * 0.92, v,
                                  dict(color=COLOR[sn], alpha=CSH[e], edgecolor=COLOR[sn], lw=0.5), COLOR[sn])
                    if i == len(METS) - 1:
                        ax.text(x, 0.30, str(len(ok)), ha="center", va="bottom",
                                fontsize=6, rotation=90)
            ax.set_ylabel(lab, fontsize=8)
            bar_ax(ax)
            ax.set_ylim(0, 1.08)
        for sn in ORDER:
            for e in EN:
                ok = succeeded(e, sn)
                cells = [f"{ci([f(r) for r in ok])[0]:.3f} ± {ci([f(r) for r in ok])[1]:.3f}" if len(ok) > 1 else
                         (f"{f(ok[0]):.3f}（1試行）" if ok else "—") for _, f in METS]
                T.append(f"| {EN[e]} | {JA[sn]} | {len(ok)} / 80 | " + " | ".join(cells) + " |")
        axes[-1].set_xticks(range(5), ["GRU", "GRU\n(input\nonce)", "Linear", "Non-\nexpans.\nlinear", "Ortho-\ngonal"],
                            fontsize=7)
        hs = [Patch(facecolor="#555555", alpha=CSH[e], edgecolor="#555555", lw=0.5, label=EN[e]) for e in EN] + \
             [Patch(facecolor="white", edgecolor="#555555", hatch="////", lw=0.6, label=f"< {FEW} succeeded runs")]
        fig.tight_layout(rect=(0, 0.11, 1, 1), h_pad=0.4)
        fig.legend(handles=hs, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.0),
                   handlelength=1.5, columnspacing=0.8, fontsize=8)
        save(fig, "rq3_probe_compact")
    T.append("")


# ---------------------------------------------------------------- 1.7
def rq3_geometry():
    from tankyu.toy.geometry import RANDOM_COS
    out("\n" + "=" * 100)
    out(f"rq3_geometry: as v1 (runs from {V1}/rq3_geometry_runs.json); dotted = E|cos| of two independent uniformly "
        f"random directions in 64-d = Gamma(32) / (sqrt(pi) Gamma(32.5)) = {RANDOM_COS:.4f}")
    R = json.load(open(f"{V1}/rq3_geometry_runs.json"))
    rnd = Line2D([], [], color="#444444", ls=":", lw=0.9, label="random directions")
    with plt.rc_context(RC):
        fig, (a, b) = plt.subplots(1, 2, figsize=(8 * CM, 8 * CM * 0.72))
        F.geo_panel(a, b, R, 2, RANDOM_COS)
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
            F.geo_panel(axes[0, j], axes[1, j], R, nd, RANDOM_COS)
            axes[0, j].set_title(f"d = {nd}")
            axes[0, j].set_xlabel("")
        axes[0, 0].set_ylabel("|cos|")
        axes[1, 0].set_ylabel("norm")
        legend_below(fig, sender_handles(F.GEO_S) + [rnd], 4, 0.07)
        save(fig, "rq3_geometry_all_d")
    T.extend(["## 幾何の図（rq3_geometry / rq3_geometry_all_d）", "",
              "両者逐次、n=4,5 の成功試行、保存したモデルから計算。|cos| は試行の平均 ± SD、ノルムは試行の幾何平均"
              "（括弧は log10 の SD から求めた ±1 SD の範囲）。最後の時刻は t = 2(d+1) − 1。"
              f"点線（random directions）= {RANDOM_COS:.4f}。", "",
              "| 新しい d | Sender | 成功試行 | |cos| t=0 | |cos| 最後 | ノルム t=0 | ノルム 最後 |", "|---|---|---|---|---|---|---|"])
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


# ---------------------------------------------------------------- numbers only (tables.md, 2026-11-29 request)
def mci(rs, key):
    m, h = ci(vals(rs, key))
    return f"{m:.3f} ± {h:.3f}"


def numbers_action_space():
    T[len(T):] = ["## RQ1：行動空間の3条件 × 新しい d=0〜3（rq1_action_space_delay_by_sender の各点）", "",
                  "n=4–7 をまとめて、シード 1–20（各点80試行）。平均 ± 95% 信頼区間の半幅（t 分布）。"
                  "Sender のみタプルの GRU はタプル用の GRU（grut）。", "",
                  "| Sender | 条件 | 指標 | d=0 | d=1 | d=2 | d=3 |", "|---|---|---|---|---|---|---|"]
    for sn in ORDER:
        for e in (4, 2, 3):
            D = [pooled(lambda n: cond(e, sn, n, nd + 1)) for nd in range(4)]
            for key in ("seen", "unseen"):
                T.append(f"| {JA[sn]} | {EN[e]} | {'既知' if key == 'seen' else '未知'} | "
                         + " | ".join(mci(r, key) for r in D) + " |")
    T.append("")


def numbers_rq2():
    T[len(T):] = ["## RQ2（rq2_n_combined、rq2_k_combined の各点）", "",
                  "両者逐次、シード 1–20（各点20試行）。平均 ± 95% 信頼区間の半幅。偶然の水準は 1/n^K。", ""]
    KN = {2: 12, 3: 48, 4: 192}
    parts = [("訓練データ12通りで固定、n=4–7（K=2）", "n", NS, lambda x, sn, gd: F.n12_src(x, sn, gd),
              lambda x: f"学習12（網羅率 {12 / x ** 2:.0%}）"),
             ("網羅率75%で固定、n=4–7（K=2）", "n", NS, lambda x, sn, gd: std(sn, x, gd, S20),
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


# ---------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="Graph/revise_ver1")
    p.add_argument("--only", default="", help="comma-separated: delay,phase,remedies,probe,geometry")
    p.add_argument("--pdf_dir", default="", help="also write PDFs of the seven paper figures here (default: none, PNG only)")
    a = p.parse_args()
    global PDF_DIR
    PDF_DIR = a.pdf_dir or None
    if PDF_DIR:
        os.makedirs(PDF_DIR, exist_ok=True)
    F.OUT = a.out
    os.makedirs(a.out, exist_ok=True)
    only = set(filter(None, a.only.replace(":", ",").split(",")))
    want = lambda k: not only or k in only
    if want("delay"):
        rq1_action_space_delay()
        rq1_action_space_delay_by_sender()
    if want("phase"):
        rq1_phase()
    if not only:
        numbers_action_space()
        numbers_rq2()
    if want("remedies"):
        remedies("rq1_remedies", NS)
        remedies("rq1_remedies_n5", (5,))
    if want("probe"):
        rq3_probe_action_space()
        rq3_probe_compact()
    if want("geometry"):
        rq3_geometry()
    if not only:
        for nm in ("rq2_n_combined", "rq2_k_combined"):  # unchanged; copied so that v2 holds every paper figure
            shutil.copy2(f"{V1}/{nm}.png", f"{a.out}/{nm}.png")
            if PDF_DIR:
                shutil.copy2(f"{V1}/{nm}.pdf", f"{PDF_DIR}/{nm}.pdf")
        out("  copied rq2_n_combined / rq2_k_combined from v1 (unchanged)")
    head = ["# 表の数値 revise_ver1（網羅率 75%、新しい d の定義、2026-11-29）", "",
            "新しい d = これまでの d − 1。K=2、n=4,5,6,7、学習に使う組み合わせ 12 / 19 / 27 / 37 通り（網羅率 75%）。"
            "成功 = 既知の正解率 ≥ 0.9。既知・未知はどちらも、すべての属性が正しい割合（greedy）。"
            "作成：`tankyu/toy/figs_1128_v2.py`。表 2〜5 と C1 は `Graph/paper_deim/figs_1128/tables.md` のまま（値は変わらない）。", ""]
    if not only:
        open(f"{a.out}/tables.md", "w").write("\n".join(head + T) + "\n")
    open(f"{a.out}/values{'_' + '_'.join(sorted(only)) if only else ''}.txt", "w").write("\n".join(F.LOG) + "\n")


if __name__ == "__main__":
    main()
