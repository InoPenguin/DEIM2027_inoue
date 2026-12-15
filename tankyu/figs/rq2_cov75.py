"""RQ2 figures split by condition (2026-12-01; reads runs only, no training).

    python -m tankyu.figs.rq2_cov75 [--out .../Graph/build/allornothing/rq2_75]

  rq2_cov75    main text: coverage 75 % only; left values n (K = 2, n = 4-7, 12 / 19 / 27 / 37 training pairs), right
               attributes K (n = 4, K = 2-4, 12 / 48 / 192 training items) = the right halves of rq2_n_combined /
               rq2_k_combined
  rq2_fixed12  appendix: 12 training combinations; left n (coverage 75, 48, 33, 24 %), right K (coverage 75, 19, 5 %)
               = the left halves of the two combined figures
Same runs, colours, line styles, 95 % t intervals and chance lines (1/n^K) as tankyu/figs/base.py rq2(); PNG
300 dpi + PDF (TrueType embedded), 17 cm wide. Also writes values.md (every point) and checks it against the RQ2 table
of Graph/build/allornothing/tables.md.
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import tankyu.figs.base as F
import tankyu.figs.allornothing as V2
from tankyu.figs.base import CM, N75, NS, ORDER, RC, ci, runs, sender_handles, std, vals, S20

KS = (2, 3, 4)
KN = {2: 12, 3: 48, 4: 192}
TABLES = "Graph/build/allornothing/tables.md"

# (title, xs, src(x, sender, game d), chance, xlabel); the x tick labels are the bare n / K
COV_N = ("values n", NS, lambda n, sn, gd: std(sn, n, gd, S20), [1 / n ** 2 for n in NS],
         "values n (training pairs " + ", ".join(str(N75[n]) for n in NS) + ")")
COV_K = ("attributes K", KS, lambda K, sn, gd: F.k_src(K, KN[K], sn, gd), [4.0 ** -K for K in KS],
         "attributes K (training items " + ", ".join(str(KN[K]) for K in KS) + ")")
FIX_N = ("values n", NS, F.n12_src, [1 / n ** 2 for n in NS],
         "values n (coverage " + ", ".join(f"{12 / n ** 2:.0%}" for n in NS) + ")")
FIX_K = ("attributes K", KS, lambda K, sn, gd: F.k_src(K, 12, sn, gd), [4.0 ** -K for K in KS],
         "attributes K (coverage " + ", ".join(f"{12 / 4 ** K:.0%}" for K in KS) + ")")


def fig2(name, halves, hfrac, out_dir):
    """two halves of 3 columns (d = 0, 1, 2) x 2 rows (seen, unseen), as figs_1128.rq2_fig with the combined layout;
    hfrac = height / width (rq2_n_combined: 0.50)"""
    H = 17 * CM * hfrac
    bot = 0.14 * 0.50 / hfrac  # keep the space for the axis caption and the legend the same in cm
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
        for ext in ("png", "pdf"):
            kw = dict(dpi=300) if ext == "png" else {}
            fig.savefig(f"{out_dir}/{name}.{ext}", bbox_inches="tight", pad_inches=0.02, **kw)
        plt.close(fig)
    F.out(f"  -> {name}.png / .pdf")


def table(name, halves):
    L = [f"## {name}", "", "| 半分 | x | Sender | 指標 | d=0 | d=1 | d=2 |", "|---|---|---|---|---|---|---|"]
    for title, xs, src, _, _ in halves:
        for x in xs:
            for sn in ORDER:
                D = [runs(src(x, sn, nd + 1)) for nd in range(3)]
                for key in ("seen", "unseen"):
                    cells = []
                    for r in D:
                        m, h = ci(vals(r, key))
                        cells.append(f"{m:.3f} ± {h:.3f}（{len(r)}）")
                    L.append(f"| {title} | {x} | {V2.JA[sn]} | {'既知' if key == 'seen' else '未知'} | "
                             + " | ".join(cells) + " |")
    return L + [""]


def check_tables():
    """the RQ2 rows that numbers_rq2 builds now == the rows in tables.md (same values)"""
    V2.T.clear()
    V2.numbers_rq2()
    now = [l for l in V2.T if l.startswith("| ") and "Sender" not in l]
    have = set(open(TABLES).read().splitlines())
    miss = [l for l in now if l not in have]
    F.out(f"tables.md check: {len(now) - len(miss)} / {len(now)} RQ2 rows identical")
    for l in miss[:10]:
        F.out("  differs: " + l)
    return len(miss) == 0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="Graph/build/allornothing/rq2_75")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    fig2("rq2_cov75", [COV_N, COV_K], 0.50, a.out)
    fig2("rq2_fixed12", [FIX_N, FIX_K], 0.47, a.out)
    same = check_tables()
    md = ["# RQ2 の図の各点（rq2_cov75 / rq2_fixed12、2026-12-01）", "",
          "両者逐次、シード 1–20。平均 ± 95% 信頼区間の半幅（t 分布）（試行数）。新しい d。"
          "作成：`tankyu/figs/rq2_cov75.py`。", "",
          f"tables.md の RQ2 の表との照合：{'すべて同じ' if same else '違いあり（values.txt を参照）'}", ""]
    md += table("rq2_cov75（網羅率 75%）", [COV_N, COV_K]) + table("rq2_fixed12（学習 12 通り）", [FIX_N, FIX_K])
    open(f"{a.out}/values.md", "w").write("\n".join(md) + "\n")
    open(f"{a.out}/values.txt", "w").write("\n".join(F.LOG) + "\n")


if __name__ == "__main__":
    main()
