import argparse
import os

import numpy as np

import tankyu.figs.base as F
import tankyu.figs.allornothing as V

from tankyu.figs.base import N75, NS, ORDER, maj, runs

JA = V.JA
DS = range(8)
NR = 50
LEGEND = ((1, "L1  seen < 1/C"), (2, "L2  seen = 1/C"), (3, "L3  seen > 1/C"), (4, "L4  L3 + unseen > 1/n"))


# 相図のレベル（L4 = 未知 > 1/n）
def level_1n(seen, unseen, n):
    k = int(round(seen * N75[n]))
    if k >= 2:
        return 4 if unseen > 1 / n else 3
    return 1 if k == 0 else 2


# 相図の各マスの値を集める
def collect():
    R = {}
    for sn in ORDER:
        for n in NS:
            for nd in DS:
                rs = list(runs(V.std20(sn, n, nd + 1)).values())
                assert len(rs) == NR, (sn, n, nd, len(rs))
                R[(sn, n, nd)] = rs
    return R


# 入口：図2 と付録の相図（Sender 5 種）、各マスの値（phase.md）
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="Graph/build/allornothing/phase")
    out = p.parse_args().out
    os.makedirs(out, exist_ok=True)
    grid = {}
    for key, rs in collect().items():
        n = key[1]
        se = [r["seen"]["both"] for r in rs]
        un = [r["unseen"]["both"] for r in rs]
        grid[key] = (float(np.mean(se)), float(np.mean(un)), maj([level_1n(a, b, n) for a, b in zip(se, un)]))
    F.draw_phase(grid, LEGEND, out, "rq1_phase_3_1n", "rq1_phase_all_1n")
    md = ["# 相図（全か無か、網羅率 75%）", "",
          f"各マス：段階（既知 / 未知の平均）。k = round(既知 × C)、C = 12 / 19 / 27 / 37、L4 は k ≥ 2 かつ 未知 > 1/n。"
          f"{NR} 試行の累積多数決。", ""]
    for sn in ORDER:
        md += [f"### {JA[sn]}", "", "| n | " + " | ".join(f"d={d}" for d in DS) + " |", "|---|" + "---|" * 8]
        for n in NS:
            md.append(f"| {n} | " + " | ".join(f"L{grid[(sn, n, d)][2]}（{grid[(sn, n, d)][0]:.2f} / {grid[(sn, n, d)][1]:.2f}）"
                                              for d in DS) + " |")
        md.append("")
    open(f"{out}/phase.md", "w").write("\n".join(md) + "\n")


if __name__ == "__main__":
    main()
