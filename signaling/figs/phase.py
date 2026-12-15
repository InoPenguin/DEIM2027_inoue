import argparse
import os

import numpy as np

import signaling.figs.base as F
import signaling.figs.allornothing as V

from signaling.figs.base import N75, NS, ORDER, maj, runs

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


# 入口：図2 と付録の相図（Sender 5 種）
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


if __name__ == "__main__":
    main()
