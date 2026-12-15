import argparse
import os
import re
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor

SENDERS = {"gru": "gru", "orth_nofb": "orth", "lin_nofb": "linear", "spec_nofb": "spec", "gru1": "gru1"}
N75 = {4: 12, 5: 19, 6: 27, 7: 37}


# 条件名（n、K、学習の組み合わせ数 N、Sender の条件名）
def cond_name(n, K, N, s, rr=False):
    return f"{'rr_' if rr else ''}covmp_n{n}k{K}N{N}_{s}"


# 条件名から train.py の引数を作る
def cond_args(cond):
    rr, n, K, N, s = re.fullmatch(r"(rr_)?covmp_n(\d+)k(\d+)N(\d+)_(\w+)", cond).groups()
    return (["--n_attr", K, "--n", n, "--holdout", "fixed_n_mp", "--n_train", N, "--sender", SENDERS[s]]
            + (["--receiver_reset_every", "2500"] if rr else []))


# (n, K, N) の組と Sender から条件名の一覧
def conds(cells, senders=tuple(SENDERS), rr=False):
    return [cond_name(n, K, N, s, rr) for n, K, N in cells for s in senders]


C75 = [(n, 2, N) for n, N in N75.items()]
N12 = [(n, 2, 12) for n in (5, 6, 7)]
K12 = [(4, K, 12) for K in (3, 4)]
K75 = [(4, 3, 48), (4, 4, 192)]

S50, S20, S10 = range(1, 51), range(1, 21), range(1, 11)
D13, D14, D58 = [1, 2, 3], [1, 2, 3, 4], [5, 6, 7, 8]
BASE = ["--updates", "10000", "--eval_every", "500"]
SAVE = BASE + ["--save_models"]
PART = SAVE + ["--reward", "partial"]

GRIDS = {
    "c75_seq_d13": (conds(C75), D13, S50, SAVE),
    "c75_seq_d4": (conds(C75), [4], S50, SAVE),
    "c75_seq_d58": (conds(C75), D58, S10, SAVE),
    "c75_seq_d58b": (conds(C75), D58, range(11, 51), SAVE),
    "c75_rr_seq": (conds(C75, rr=True), D14, S50, SAVE),
    "c75_k_d2": (conds(K75), [2], S20, SAVE),
    "e3_cov": (conds(K75), [1, 3], S20, SAVE),
    "cov_n": (conds([(4, 2, 12)] + N12), D13, S50, BASE),
    "cov_k": (conds(K12), D13, S50, BASE),
    "f12_d4": (conds(N12 + K12), [4], S50, SAVE),
    "f12_d58": (conds(N12), D58, S50, SAVE),
    "f12_d5k": (conds(K12), [5], S50, SAVE),
    "c75_part_d14": (conds(C75), D14, S50, PART),
    "c75_part_d58": (conds(C75), D58, S10, PART),
    "c75_part_d58b": (conds(C75), D58, range(11, 51), PART),
    "c75_part_rr_seq": (conds(C75, rr=True), D14, S50, PART),
    "cov_n_part": (conds(N12), D13, S50, PART),
    "cov_k_part": (conds(K12), D13, S50, PART),
    "f12_part_d45": (conds(N12 + K12), [4, 5], S50, PART),
    "f12_part_d68": (conds(N12), [6, 7, 8], S50, PART),
}
for _o, _lr in {"adamw": "0.001", "sgd": "1", "sgdm": "0.1", "rmsprop": "0.003"}.items():
    _s = ("gru", "orth_nofb", "lin_nofb", "spec_nofb") + (("gru1",) if _o == "sgd" else ())
    GRIDS[f"c75_opt_{_o}"] = (conds(C75, _s), [1], S10, SAVE + ["--optimizer", _o, "--lr", _lr])


# 試行の重さの目安（重いものから先に流す）
def cost(cmd):
    a = dict(zip(cmd[3::2], cmd[4::2]))
    return -int(a["--delay"]) * int(a["--n_attr"]) * (1 + int(a["--n"]) / 10)


# グリッドのうち、まだ結果のない試行のコマンド一覧
def jobs_of(grids, root):
    jobs = []
    for grid in grids:
        conditions, delays, seeds, extra = GRIDS[grid]
        for cond in conditions:
            for d in delays:
                for s in seeds:
                    out = os.path.join(root, grid, cond, f"delay{d}_seed{s}.json")
                    if not os.path.exists(out):
                        jobs.append(["python", "-m", "tankyu.toy.train", "--delay", str(d), "--seed", str(s),
                                     "--out", out] + cond_args(cond) + extra)
    return sorted(jobs, key=cost)


# 1試行を実行（ほかのジョブが実行中の試行は飛ばす）
def run(cmd, env):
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
    return r.stdout.strip() + (("\nERR " + " ".join(cmd) + "\n" + r.stderr[-2000:]) if r.returncode else "")


# 入口：グリッドの残りの試行を並列に実行
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--grid", required=True, help="comma-separated grid names (see GRIDS)")
    p.add_argument("--root", default="results/toy")
    p.add_argument("--workers", type=int, default=64)
    a = p.parse_args()
    jobs = jobs_of(a.grid.split(","), a.root)
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    print(f"{len(jobs)} runs", flush=True)
    with ThreadPoolExecutor(a.workers) as ex:
        for line in ex.map(lambda c: run(c, env), jobs):
            print(line, flush=True)


if __name__ == "__main__":
    main()
