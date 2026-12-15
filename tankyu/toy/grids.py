import argparse
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor

SENDER_OF = {"gru": "gru", "lin_nofb": "linear", "spec_nofb": "spec", "orth_nofb": "orth", "gru1": "gru1", "grut": "grut"}
ALL4 = ("gru", "orth_nofb", "lin_nofb", "spec_nofb")
ALL5 = ALL4 + ("gru1",)
COVLEVEL = {25: {4: 4, 5: 6, 6: 9, 7: 12}, 50: {4: 8, 5: 12, 6: 18, 7: 24}, 75: {4: 12, 5: 19, 6: 27, 7: 37},
            90: {4: 14, 5: 22, 6: 32, 7: 44}}
C75 = [(n, COVLEVEL[75][n]) for n in (4, 5, 6, 7)]


# 網羅率の条件名（n、学習の組み合わせ数 N、Sender）
def cov_cond(n, N, s):
    return f"{'covfix' if N == n else 'covmp'}_n{n}k2N{N}_{s}"


CONDITIONS = {}
for _n, _K, _N in [(n, 2, N) for n, N in C75] + [(5, 2, 12), (6, 2, 12), (7, 2, 12), (4, 3, 12), (4, 4, 12),
                                               (4, 3, 48), (4, 4, 192)]:
    for _s in ALL5 + ("grut",):
        CONDITIONS[f"covmp_n{_n}k{_K}N{_N}_{_s}"] = ["--n_attr", str(_K), "--n", str(_n), "--holdout", "fixed_n_mp",
                                                   "--n_train", str(_N), "--sender", SENDER_OF[_s]]
for _c in list(CONDITIONS):
    CONDITIONS["rr_" + _c] = CONDITIONS[_c] + ["--receiver_reset_every", "2500"]

S10, S20 = list(range(1, 11)), list(range(1, 21))
G1_3, G1_4 = [1, 2, 3], [1, 2, 3, 4]
BASE = ["--updates", "10000", "--eval_every", "500"]
SV = BASE + ["--save_models"]
PT = SV + ["--reward", "partial"]
C75_SEQ = [cov_cond(n, N, s) for n, N in C75 for s in ALL5]
C75_STUP = [cov_cond(n, N, "grut" if s == "gru" else s) for n, N in C75 for s in ALL5]
F12_N = [f"covmp_n{n}k2N12_{s}" for n in (5, 6, 7) for s in ALL5]
F12_K = [f"covmp_n4k{K}N12_{s}" for K in (3, 4) for s in ALL5]
K75 = [f"covmp_n4k{K}N{N}_{s}" for K, N in ((3, 48), (4, 192)) for s in ALL5]

GRIDS = {
    "c75_seq_d13": dict(conditions=C75_SEQ, delays=G1_3, seeds=S20, extra=SV),
    "c75_seq_d4": dict(conditions=C75_SEQ, delays=[4], seeds=S20, extra=SV),
    "c75_seq_d58": dict(conditions=C75_SEQ, delays=[5, 6, 7, 8], seeds=S10, extra=SV),
    "c75_seq_d58b": dict(conditions=C75_SEQ, delays=[5, 6, 7, 8], seeds=list(range(11, 21)), extra=SV),
    "c75_stup": dict(conditions=C75_STUP, delays=G1_4, seeds=S20, extra=SV + ["--receiver", "step_tuple"]),
    "c75_rtup": dict(conditions=C75_SEQ, delays=G1_4, seeds=S20, extra=SV + ["--receiver", "joint"]),
    "c75_rr_seq": dict(conditions=["rr_" + c for c in C75_SEQ], delays=G1_4, seeds=S20, extra=SV),
    "c75_rr_stup": dict(conditions=["rr_" + c for c in C75_STUP], delays=G1_4, seeds=S20,
                        extra=SV + ["--receiver", "step_tuple"]),
    "c75_rr_rtup": dict(conditions=["rr_" + c for c in C75_SEQ], delays=G1_4, seeds=S20,
                        extra=SV + ["--receiver", "joint"]),
    "c75_k_d2": dict(conditions=K75, delays=[2], seeds=S20, extra=SV),
    "e3_cov": dict(conditions=K75, delays=[1, 3], seeds=S20, extra=SV),
    "cov_n": dict(conditions=[f"covmp_n{n}k2N12_{s}" for n in (4, 5, 6, 7) for s in ALL5], delays=G1_3, seeds=S20,
                  extra=BASE),
    "cov_k": dict(conditions=F12_K, delays=G1_3, seeds=S20, extra=BASE),
    "f12_d4": dict(conditions=F12_N + F12_K, delays=[4], seeds=S20, extra=SV),
    "f12_d58": dict(conditions=F12_N, delays=[5, 6, 7, 8], seeds=S20, extra=SV),
    "f12_d5k": dict(conditions=F12_K, delays=[5], seeds=S20, extra=SV),
    "c75_part_d14": dict(conditions=C75_SEQ, delays=G1_4, seeds=S20, extra=PT),
    "c75_part_d58": dict(conditions=C75_SEQ, delays=[5, 6, 7, 8], seeds=S10, extra=PT),
    "c75_part_d58b": dict(conditions=C75_SEQ, delays=[5, 6, 7, 8], seeds=list(range(11, 21)), extra=PT),
    "c75_part_rr_seq": dict(conditions=["rr_" + c for c in C75_SEQ], delays=G1_4, seeds=S20, extra=PT),
    "cov_n_part": dict(conditions=F12_N, delays=G1_3, seeds=S20, extra=PT),
    "cov_k_part": dict(conditions=F12_K, delays=G1_3, seeds=S20, extra=PT),
    "f12_part_d45": dict(conditions=F12_N + F12_K, delays=[4, 5], seeds=S20, extra=PT),
    "f12_part_d68": dict(conditions=F12_N, delays=[6, 7, 8], seeds=S20, extra=PT),
}
for _o, _lr in {"adamw": "0.001", "sgd": "1", "sgdm": "0.1", "rmsprop": "0.003"}.items():
    GRIDS[f"c75_opt_{_o}"] = dict(conditions=[cov_cond(n, N, s) for n, N in C75
                                              for s in ALL4 + (("gru1",) if _o == "sgd" else ())],
                                  delays=[1], seeds=S10, extra=SV + ["--optimizer", _o, "--lr", _lr])

EXT_SEEDS = list(range(21, 51))
EXT = {
    "x50_all": [("c75_seq_d13", G1_3), ("c75_seq_d4", [4]), ("c75_seq_d58b", [5, 6, 7, 8]),
                ("c75_rr_seq", G1_4), ("cov_n", G1_3), ("cov_k", G1_3),
                ("f12_d4", [4]), ("f12_d58", [5, 6, 7, 8]), ("f12_d5k", [5])],
    "x50_part": [("c75_part_d14", G1_4), ("c75_part_d58b", [5, 6, 7, 8]), ("c75_part_rr_seq", G1_4),
                 ("cov_n_part", G1_3), ("cov_k_part", G1_3), ("f12_part_d45", [4, 5]), ("f12_part_d68", [6, 7, 8])],
}


# 1試行の出力先と実行コマンド
def command(grid, cond, d, s, root):
    out = os.path.join(root, grid, cond, f"delay{d}_seed{s}.json")
    return out, ["python", "-m", "tankyu.toy.train", "--delay", str(d), "--seed", str(s), "--out", out] \
        + CONDITIONS[cond] + GRIDS[grid]["extra"]


# グリッドのうち、まだ結果のない試行のコマンド一覧
def jobs_of(grids, root, only=None, delays=None, seeds=None):
    jobs = []
    for grid in grids:
        if grid in EXT:
            for g2, ds in EXT[grid]:
                for cond in GRIDS[g2]["conditions"]:
                    for d in ds:
                        for s in EXT_SEEDS:
                            out, cmd = command(g2, cond, d, s, root)
                            if not os.path.exists(out):
                                jobs.append(cmd)
            continue
        g = GRIDS[grid]
        for cond in g["conditions"]:
            if only and cond not in only:
                continue
            for d in g["delays"]:
                if delays and d not in delays:
                    continue
                for s in g["seeds"]:
                    if seeds and s not in seeds:
                        continue
                    out, cmd = command(grid, cond, d, s, root)
                    if not os.path.exists(out):
                        jobs.append(cmd)
    def cost(c):
        a = {c[i]: c[i + 1] for i in range(3, len(c) - 1) if c[i].startswith("--")}
        return -max(int(a["--delay"]), 1) * int(a["--n_attr"]) * (1 + int(a["--n"]) / 10)
    return sorted(jobs, key=cost)


# コマンドを並列に実行（ほかのジョブが実行中の試行は飛ばす）
def run_all(jobs, workers):
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

    def run(cmd):
        out = cmd[cmd.index("--out") + 1]
        if os.path.exists(out):
            return f"skip (done meanwhile) {out}"
        claim = out + ".claim"
        os.makedirs(os.path.dirname(out), exist_ok=True)
        try:
            os.close(os.open(claim, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
        except FileExistsError:
            if time.time() - os.path.getmtime(claim) < 2700:
                return f"skip (claimed) {out}"
            os.utime(claim)
        r = subprocess.run(cmd, capture_output=True, text=True, env=env)
        try:
            os.remove(claim)
        except OSError:
            pass
        return (r.stdout.strip() or "") + (("\nERR " + " ".join(cmd) + "\n" + r.stderr[-2000:]) if r.returncode else "")

    print(f"{len(jobs)} runs", flush=True)
    with ThreadPoolExecutor(workers) as ex:
        for line in ex.map(run, jobs):
            print(line, flush=True)


# 入口
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--grid", required=True, help="comma-separated grid names (see GRIDS)")
    p.add_argument("--root", default="results/toy")
    p.add_argument("--workers", type=int, default=64)
    p.add_argument("--only", default="", help="comma-separated condition names to keep")
    p.add_argument("--delays", default="", help="comma-separated delays to keep")
    p.add_argument("--seeds", default="", help="comma-separated seeds to keep")
    a = p.parse_args()
    ints = lambda s: [int(x) for x in s.split(",") if x]
    run_all(jobs_of(a.grid.split(","), a.root, set(filter(None, a.only.split(","))), ints(a.delays), ints(a.seeds)), a.workers)


if __name__ == "__main__":
    main()
