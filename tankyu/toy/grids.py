import argparse
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor

SENDER_OF = {"gru": "gru", "lin_nofb": "linear", "spec_nofb": "spec", "orth_nofb": "orth", "gru1": "gru1", "grut": "grut"}
NCELL = {"n3": 3, "n4": 4, "k5m1": 5, "n7": 7}
ALL4 = ("gru", "orth_nofb", "lin_nofb", "spec_nofb")
RQ3 = ("gru", "lin_nofb", "orth_nofb")

CONDITIONS = {}
for _c, _n in NCELL.items():
    for _s in ALL4 + ("gru1", "grut"):
        CONDITIONS[f"seq_{_c}_{_s}"] = ["--n_attr", "2", "--n", str(_n), "--holdout", "diag", "--sender", SENDER_OF[_s]]
for _s in ALL4:
    CONDITIONS[f"a2n3sum_{_s}"] = ["--n_attr", "2", "--n", "3", "--holdout", "sum", "--sender", SENDER_OF[_s]]
for _K in (3, 4, 5):
    for _s in RQ3:
        CONDITIONS[f"a{_K}n3_{_s}"] = ["--n_attr", str(_K), "--n", "3", "--holdout", "sum", "--sender", SENDER_OF[_s]]
for _K in (2, 3, 4):
    CONDITIONS[f"a{_K}n3sum_gru1" if _K == 2 else f"a{_K}n3_gru1"] = ["--n_attr", str(_K), "--n", "3", "--holdout", "sum",
                                                                      "--sender", "gru1"]
for _s in RQ3:
    CONDITIONS[f"a4n3sub18_{_s}"] = ["--n_attr", "4", "--n", "3", "--holdout", "sum_subset", "--n_train", "18",
                                     "--sender", SENDER_OF[_s]]

ALL5 = ALL4 + ("gru1",)
for _n in (4, 5, 6, 7):
    for _K in (2, 3, 4):
        for _N in (8, 10, 12):
            for _s in ALL5:
                CONDITIONS[f"cov_n{_n}k{_K}N{_N}_{_s}"] = ["--n_attr", str(_K), "--n", str(_n), "--holdout", "fixed_n",
                                                         "--n_train", str(_N), "--sender", SENDER_OF[_s]]

for _n, _K in ((4, 2), (5, 2), (6, 2), (7, 2), (4, 3), (4, 4)):
    for _s in ALL5:
        CONDITIONS[f"covmp_n{_n}k{_K}N12_{_s}"] = ["--n_attr", str(_K), "--n", str(_n), "--holdout", "fixed_n_mp",
                                                  "--n_train", "12", "--sender", SENDER_OF[_s]]

for _c, _n in NCELL.items():
    for _s in ALL5:
        CONDITIONS[f"k1_{_c}_{_s}"] = ["--n_attr", "1", "--n", str(_n), "--holdout", "none", "--sender", SENDER_OF[_s]]

for _c, _n in NCELL.items():
    for _s in ALL5:
        CONDITIONS[f"voc2n_{_c}_{_s}"] = CONDITIONS[f"seq_{_c}_{_s}"] + ["--vocab", str(2 * _n)]


NBIG = {"n10": 10, "n15": 15, "n20": 20}
for _c, _n in NBIG.items():
    for _s in ("gru", "orth_nofb", "grut"):
        CONDITIONS[f"seq_{_c}_{_s}"] = ["--n_attr", "2", "--n", str(_n), "--holdout", "diag", "--sender", SENDER_OF[_s]]
        CONDITIONS[f"voc2n_{_c}_{_s}"] = CONDITIONS[f"seq_{_c}_{_s}"] + ["--vocab", str(2 * _n)]
CONDITIONS["voc2n_n7_grut"] = CONDITIONS["seq_n7_grut"] + ["--vocab", "14"]
for _c, _n in NCELL.items():
    for _s in ALL5:
        CONDITIONS[f"vocsq_{_c}_{_s}"] = CONDITIONS[f"seq_{_c}_{_s}"] + ["--vocab", str(_n * _n)]
for _c in list(NCELL) + list(NBIG):
    for _s in ALL5 + ("grut",):
        if f"seq_{_c}_{_s}" in CONDITIONS:
            CONDITIONS[f"rr_{_c}_{_s}"] = CONDITIONS[f"seq_{_c}_{_s}"] + ["--receiver_reset_every", "2500"]

for _K, _N in ((3, 48), (4, 192)):
    for _s in ALL5:
        CONDITIONS[f"covmp_n4k{_K}N{_N}_{_s}"] = ["--n_attr", str(_K), "--n", "4", "--holdout", "fixed_n_mp",
                                                 "--n_train", str(_N), "--sender", SENDER_OF[_s]]

COVLEVEL = {25: {4: 4, 5: 6, 6: 9, 7: 12}, 50: {4: 8, 5: 12, 6: 18, 7: 24}, 75: {4: 12, 5: 19, 6: 27, 7: 37},
            90: {4: 14, 5: 22, 6: 32, 7: 44}}
for _lv in COVLEVEL.values():
    for _n, _N in _lv.items():
        for _s in ALL5:
            if _N == _n:
                CONDITIONS[f"covfix_n{_n}k2N{_N}_{_s}"] = ["--n_attr", "2", "--n", str(_n), "--holdout", "fixed_n",
                                                         "--n_train", str(_N), "--sender", SENDER_OF[_s]]
            else:
                CONDITIONS[f"covmp_n{_n}k2N{_N}_{_s}"] = ["--n_attr", "2", "--n", str(_n), "--holdout", "fixed_n_mp",
                                                        "--n_train", str(_N), "--sender", SENDER_OF[_s]]
COV_REUSE = {(4, 12), (5, 12), (7, 12)}


def cov_cond(n, N, s):
    return f"{'covfix' if N == n else 'covmp'}_n{n}k2N{N}_{s}"


BASE = ["--updates", "10000", "--eval_every", "500"]
SEQ_GO = [f"seq_{c}_{s}" for c in ("n3", "n4", "n7", "k5m1") for s in ("gru", "orth_nofb")]
D18, S10 = list(range(1, 9)), list(range(1, 11))
S20, NC4 = list(range(1, 21)), ("n3", "n4", "k5m1", "n7")
NC7 = NC4 + ("n10", "n15", "n20")

GRIDS = {
    "e6_part_d03": dict(conditions=[f"seq_{c}_{s}" for c in NC4 for s in ALL5], delays=[0, 1, 2, 3], seeds=S20,
                        extra=BASE + ["--save_models", "--reward", "partial"]),
    "e6_part_d48": dict(conditions=[f"seq_{c}_{s}" for c in NC4 for s in ALL5], delays=[4, 5, 6, 7, 8], seeds=S10,
                        extra=BASE + ["--save_models", "--reward", "partial"]),
    "e7_part90_d03": dict(conditions=[cov_cond(n, N, s) for n, N in COVLEVEL[90].items() for s in ALL5],
                          delays=[0, 1, 2, 3], seeds=S20, extra=BASE + ["--save_models", "--reward", "partial"]),
    "e7_part90_d48": dict(conditions=[cov_cond(n, N, s) for n, N in COVLEVEL[90].items() for s in ALL5],
                          delays=[4, 5, 6, 7, 8], seeds=S10, extra=BASE + ["--save_models", "--reward", "partial"]),
    "e7_all90_d48": dict(conditions=[cov_cond(n, N, s) for n, N in COVLEVEL[90].items() for s in ALL5],
                         delays=[4, 5, 6, 7, 8], seeds=S10, extra=BASE),
    "vocsq_d03": dict(conditions=[f"vocsq_{c}_{s}" for c in ("n3", "n4", "k5m1", "n7") for s in ALL5],
                      delays=[0, 1, 2, 3], seeds=S20, extra=BASE + ["--save_models"]),
    **{f"covlv{lv}": dict(conditions=[cov_cond(n, N, s) for n, N in COVLEVEL[lv].items() if (n, N) not in COV_REUSE
                                      for s in ALL5], delays=[0, 1, 2, 3], seeds=S20, extra=BASE)
       for lv in (75, 50, 25, 90)},
    "rr_mix2": dict(conditions=[f"rr_{c}_{s}" for c in NC4 for s in ("grut", "gru1", "lin_nofb", "spec_nofb", "orth_nofb")],
                    delays=[1], seeds=S20, extra=BASE + ["--save_models", "--receiver", "step_tuple"]),
    "e5_tw": dict(conditions=[f"seq_{c}_{s}" for c in ("n4", "k5m1") for s in ("grut", "orth_nofb")],
                  delays=[1, 2, 3, 4], seeds=S20, extra=BASE + ["--save_models", "--receiver", "tuple_walk"]),
    "e5_tw_n37": dict(conditions=["seq_n3_grut", "seq_n7_grut"], delays=[1, 2, 3, 4], seeds=S20,
                      extra=BASE + ["--save_models", "--receiver", "tuple_walk"]),
    "e5_tw_part": dict(conditions=[f"seq_{c}_{s}" for c in ("n4", "k5m1") for s in ("grut", "orth_nofb")],
                       delays=[1, 2, 3, 4], seeds=S20,
                       extra=BASE + ["--save_models", "--receiver", "tuple_walk", "--reward", "partial"]),
    "e5_joint": dict(conditions=[f"seq_{c}_orth_nofb" for c in ("n4", "k5m1")], delays=[2, 3, 4], seeds=S20,
                     extra=BASE + ["--save_models", "--receiver", "joint"]),
    "e5_joint_part": dict(conditions=[f"seq_{c}_{s}" for c in ("n4", "k5m1") for s in ("gru", "orth_nofb")],
                          delays=[2, 3, 4], seeds=S20,
                          extra=BASE + ["--save_models", "--receiver", "joint", "--reward", "partial"]),
    "e1_mix2": dict(conditions=[f"seq_{c}_{s}" for c in NC4 for s in ("gru1", "lin_nofb", "spec_nofb", "orth_nofb")],
                    delays=[1], seeds=S20, extra=BASE + ["--save_models", "--receiver", "step_tuple"]),
    "e2a_d0": dict(conditions=[f"seq_{c}_{s}" for c in NC7 for s in ("grut", "orth_nofb")], delays=[0], seeds=S20,
                   extra=BASE + ["--save_models", "--reward", "partial"]),
    "e2a_d1": dict(conditions=[f"seq_{c}_{s}" for c in NC7 for s in ("gru", "orth_nofb")], delays=[1], seeds=S20,
                   extra=BASE + ["--save_models", "--reward", "partial"]),
    "e2b_d0": dict(conditions=[f"seq_{c}_{s}" for c in NC7 for s in ("grut", "orth_nofb")], delays=[0], seeds=S20,
                   extra=BASE + ["--save_models", "--receiver_loss", "ce"]),
    "e2b_d1": dict(conditions=[f"seq_{c}_{s}" for c in NC7 for s in ("gru", "orth_nofb")], delays=[1], seeds=S20,
                   extra=BASE + ["--save_models", "--receiver_loss", "ce"]),
    "e3_cov": dict(conditions=[f"covmp_n4k{K}N{N}_{s}" for K, N in ((3, 48), (4, 192)) for s in ALL5], delays=[0, 1, 3],
                   seeds=S20, extra=BASE + ["--save_models"]),
    "e4_part": dict(conditions=[f"seq_{c}_{s}" for c in ("n4", "k5m1") for s in ("gru", "orth_nofb")],
                    delays=[0, 2, 3, 4], seeds=S20, extra=BASE + ["--save_models", "--reward", "partial"]),
    "e4_stage": dict(conditions=[f"seq_{c}_{s}" for c in ("n4", "k5m1") for s in ("gru", "orth_nofb")],
                     delays=[1, 2, 3, 4], seeds=S20, extra=BASE + ["--save_models", "--reward", "stage"]),
    "e4_base": dict(conditions=[f"seq_{c}_{s}" for c in ("n4", "k5m1") for s in ("gru", "orth_nofb")],
                    delays=[4], seeds=list(range(11, 21)), extra=BASE + ["--save_models"]),
    "rr_d0t": dict(conditions=[f"rr_{c}_grut" for c in NC4], delays=[0], seeds=S20, extra=BASE + ["--save_models"]),
    "rr_d0s": dict(conditions=[f"rr_{c}_{s}" for c in NC4 for s in ALL5], delays=[0], seeds=S20,
                   extra=BASE + ["--save_models"]),
    "rr_d1": dict(conditions=[f"rr_{c}_{s}" for c in NC4 for s in ALL5], delays=[1], seeds=S20,
                  extra=BASE + ["--save_models"]),
    "rr_smoke": dict(conditions=[f"seq_{c}_{s}" for c in NC4 for s in ("gru", "orth_nofb")], delays=[2], seeds=[1],
                     extra=["--updates", "600", "--eval_every", "100", "--receiver_reset_every", "200"]),
    "big_d0t": dict(conditions=[f"{v}_{c}_grut" for c in NBIG for v in ("seq", "voc2n")] + ["voc2n_n7_grut"],
                    delays=[0], seeds=S20, extra=BASE + ["--save_models"]),
    "big_d0s": dict(conditions=[f"{v}_{c}_{s}" for c in NBIG for v in ("seq", "voc2n") for s in ("gru", "orth_nofb")],
                    delays=[0], seeds=S20, extra=BASE + ["--save_models"]),
    "big_d1": dict(conditions=[f"{v}_{c}_{s}" for c in NBIG for v in ("seq", "voc2n") for s in ("gru", "orth_nofb")],
                   delays=[1], seeds=S20, extra=BASE + ["--save_models"]),
    "rrbig_d0": dict(conditions=[f"rr_{c}_{s}" for c in NBIG for s in ("grut", "gru", "orth_nofb")], delays=[0],
                     seeds=S20, extra=BASE + ["--save_models"]),
    "rrbig_d1": dict(conditions=[f"rr_{c}_{s}" for c in NBIG for s in ("gru", "orth_nofb")], delays=[1], seeds=S20,
                     extra=BASE + ["--save_models"]),
    "seq_count": dict(conditions=SEQ_GO, delays=D18, seeds=S10, extra=BASE + ["--save_models"]),
    "linctl_main": dict(conditions=[f"seq_{c}_{s}" for c in ("n3", "n4", "k5m1", "n7") for s in ("lin_nofb", "spec_nofb")],
                        delays=D18, seeds=S10, extra=BASE),
    "linctl_prereg": dict(conditions=[f"seq_{c}_{s}" for c in ("n3", "n4", "k5m1", "n7") for s in ALL4],
                          delays=[1, 2, 3], seeds=list(range(11, 21)), extra=BASE + ["--save_models"]),
    "gru1_s1_20": dict(conditions=["seq_n4_gru1", "seq_k5m1_gru1"], delays=[1, 2, 3], seeds=list(range(1, 21)),
                       extra=BASE + ["--save_models"]),
    "gru1_seq_s1_20": dict(conditions=["seq_n3_gru1", "seq_n7_gru1"], delays=[1, 2, 3], seeds=list(range(1, 21)),
                           extra=BASE + ["--save_models"]),
    "gru1_seq_d48": dict(conditions=[f"seq_{c}_gru1" for c in ("n3", "n4", "k5m1", "n7")], delays=[4, 5, 6, 7, 8],
                         seeds=S10, extra=BASE + ["--save_models"]),
    "gru1_opt_sgd": dict(conditions=[f"seq_{c}_gru1" for c in ("n3", "n4", "k5m1", "n7")], delays=[1], seeds=S10,
                         extra=BASE + ["--optimizer", "sgd", "--lr", "1"]),
    "gru1_rq3": dict(conditions=["a2n3sum_gru1", "a3n3_gru1", "a4n3_gru1"], delays=[1, 2, 3], seeds=list(range(1, 21)),
                     extra=BASE),
    "fail_seq": dict(conditions=[f"seq_{c}_{s}" for c in ("n4", "k5m1") for s in ("gru", "orth_nofb")],
                     delays=[1, 3, 4, 5, 6], seeds=S10, extra=BASE + ["--save_models", "--save_every", "1000"]),
    "fail_lin": dict(conditions=[f"seq_{c}_{s}" for c in ("n4", "k5m1") for s in ("lin_nofb", "spec_nofb")],
                     delays=[4, 5, 6], seeds=S10, extra=BASE + ["--save_models", "--save_every", "1000"]),
    "voc2n_d03": dict(conditions=[f"voc2n_{c}_{s}" for c in ("n3", "n4", "k5m1", "n7") for s in ALL5], delays=[0, 1, 2, 3],
                      seeds=list(range(1, 21)), extra=BASE + ["--save_models"]),
    "voc2n_d48": dict(conditions=[f"voc2n_{c}_{s}" for c in ("n3", "n4", "k5m1", "n7") for s in ALL5],
                      delays=[4, 5, 6, 7, 8], seeds=S10, extra=BASE + ["--save_models"]),
    "d0_seq": dict(conditions=[f"seq_{c}_{s}" for c in ("n3", "n4", "k5m1", "n7") for s in ALL5], delays=[0],
                   seeds=list(range(1, 21)), extra=BASE + ["--save_models"]),
    "d0_grut": dict(conditions=[f"seq_{c}_grut" for c in ("n3", "n4", "k5m1", "n7")], delays=[0],
                    seeds=list(range(1, 21)), extra=BASE + ["--save_models"]),
    "mix_tuple_step": dict(conditions=[f"seq_{c}_grut" for c in ("n3", "n4", "k5m1", "n7")], delays=[1, 2, 3, 4],
                           seeds=list(range(1, 21)), extra=BASE + ["--save_models", "--receiver", "step_tuple"]),
    "mix_step_joint": dict(conditions=[f"seq_{c}_gru" for c in ("n3", "n4", "k5m1", "n7")], delays=[2, 3, 4],
                           seeds=list(range(1, 21)), extra=BASE + ["--save_models", "--receiver", "joint"]),
    "cov_pre": dict(conditions=[f"cov_n4k2N{N}_{s}" for N in (8, 10, 12) for s in RQ3], delays=[0, 1], seeds=S10,
                    extra=BASE),
    "cov_n": dict(conditions=[f"covmp_n{n}k2N12_{s}" for n in (4, 5, 6, 7) for s in ALL5], delays=[0, 1, 2, 3],
                  seeds=list(range(1, 21)), extra=BASE),
    "cov_k": dict(conditions=[f"covmp_n4k{K}N12_{s}" for K in (3, 4) for s in ALL5], delays=[0, 1, 2, 3],
                  seeds=list(range(1, 21)), extra=BASE),
    **{f"disc{g.replace('0.', '')}": dict(conditions=[f"seq_{c}_{s}" for c in ("n4", "k5m1") for s in ALL5],
                                          delays=[0, 1, 2, 3, 4], seeds=S10, extra=BASE + ["--gamma", g])
       for g in ("0.9", "0.95", "0.8")},
    "a2c": dict(conditions=[f"seq_{c}_{s}" for c in ("n4", "k5m1") for s in ALL5], delays=[0, 1, 2, 3, 4], seeds=S10,
                extra=BASE + ["--algo", "a2c", "--gamma", "0.99", "--gae_lambda", "0.95", "--value_coef", "0.5"]),
    "k1_d03": dict(conditions=[f"k1_{c}_{s}" for c in ("n3", "n4", "k5m1", "n7") for s in ALL5], delays=[0, 1, 2, 3],
                   seeds=list(range(1, 21)), extra=BASE + ["--save_models"]),
    "k1_d48": dict(conditions=[f"k1_{c}_{s}" for c in ("n3", "n4", "k5m1", "n7") for s in ALL5], delays=[4, 5, 6, 7, 8],
                   seeds=S10, extra=BASE + ["--save_models"]),
    "a2n3_sum": dict(conditions=[f"a2n3sum_{s}" for s in ("gru", "lin_nofb", "spec_nofb", "orth_nofb")],
                     delays=[1, 2, 3], seeds=S10, extra=BASE),
    "a3_tasks": dict(conditions=[f"a3n3_{s}" for s in RQ3], delays=[1, 2, 3, 4], seeds=S10, extra=BASE),
    "attr_a4n3": dict(conditions=[f"a4n3_{s}" for s in RQ3], delays=[1, 2, 3, 4], seeds=S10, extra=BASE),
    "attr_a5n3": dict(conditions=[f"a5n3_{s}" for s in RQ3], delays=[1, 2, 3, 4], seeds=S10, extra=BASE),
    "rq3_s11_20": dict(conditions=[f"{c}_{s}" for c in ("a2n3sum", "a3n3", "a4n3") for s in RQ3], delays=[1, 2, 3],
                       seeds=list(range(11, 21)), extra=BASE),
    "rq3_sub18": dict(conditions=[f"a4n3sub18_{s}" for s in RQ3], delays=[1, 2, 3], seeds=S10, extra=BASE),
    "e0_seq": dict(conditions=SEQ_GO, delays=D18, seeds=S10, extra=BASE + ["--entropy", "0"]),
    "e0001_seq": dict(conditions=SEQ_GO, delays=D18, seeds=S10, extra=BASE + ["--entropy", "0.001"]),
    "e0003_seq": dict(conditions=SEQ_GO, delays=D18, seeds=S10, extra=BASE + ["--entropy", "0.003"]),
}
C75 = [(n, COVLEVEL[75][n]) for n in (4, 5, 6, 7)]
for _n, _N in C75:
    CONDITIONS[cov_cond(_n, _N, "grut")] = ["--n_attr", "2", "--n", str(_n), "--holdout", "fixed_n_mp", "--n_train",
                                            str(_N), "--sender", "grut"]
    for _s in ALL5 + ("grut",):
        CONDITIONS["rr_" + cov_cond(_n, _N, _s)] = CONDITIONS[cov_cond(_n, _N, _s)] + ["--receiver_reset_every", "2500"]
SV = BASE + ["--save_models"]
C75_SEQ = [cov_cond(n, N, s) for n, N in C75 for s in ALL5]
C75_STUP = [cov_cond(n, N, "grut" if s == "gru" else s) for n, N in C75 for s in ALL5]
G1_4 = [1, 2, 3, 4]
GRIDS.update({
    "c75_seq_d13": dict(conditions=C75_SEQ, delays=[1, 2, 3], seeds=S20, extra=SV),
    "c75_seq_d4": dict(conditions=C75_SEQ, delays=[4], seeds=S20, extra=SV),
    "c75_seq_d58": dict(conditions=C75_SEQ, delays=[5, 6, 7, 8], seeds=S10, extra=SV),
    "c75_stup": dict(conditions=C75_STUP, delays=G1_4, seeds=S20, extra=SV + ["--receiver", "step_tuple"]),
    "c75_rtup": dict(conditions=C75_SEQ, delays=G1_4, seeds=S20, extra=SV + ["--receiver", "joint"]),
    "c75_rr_seq": dict(conditions=["rr_" + c for c in C75_SEQ], delays=G1_4, seeds=S20, extra=SV),
    "c75_rr_stup": dict(conditions=["rr_" + c for c in C75_STUP], delays=G1_4, seeds=S20,
                        extra=SV + ["--receiver", "step_tuple"]),
    "c75_rr_rtup": dict(conditions=["rr_" + c for c in C75_SEQ], delays=G1_4, seeds=S20,
                        extra=SV + ["--receiver", "joint"]),
    "c75_part_d14": dict(conditions=C75_SEQ, delays=G1_4, seeds=S20, extra=SV + ["--reward", "partial"]),
    "c75_part_d58": dict(conditions=C75_SEQ, delays=[5, 6, 7, 8], seeds=S10, extra=SV + ["--reward", "partial"]),
    "c75_k_d2": dict(conditions=[f"covmp_n4k{K}N{N}_{s}" for K, N in ((3, 48), (4, 192)) for s in ALL5], delays=[2],
                     seeds=S20, extra=SV),
})
for _o, _lr in {"adamw": "0.001", "sgd": "1", "sgdm": "0.1", "rmsprop": "0.003"}.items():
    GRIDS[f"c75_opt_{_o}"] = dict(conditions=[cov_cond(n, N, s) for n, N in C75
                                              for s in ALL4 + (("gru1",) if _o == "sgd" else ())],
                                  delays=[1], seeds=S10, extra=SV + ["--optimizer", _o, "--lr", _lr])
C75_GRIDS = ["c75_seq_d13", "c75_seq_d4", "c75_seq_d58", "c75_stup", "c75_rtup", "c75_rr_seq", "c75_rr_stup",
             "c75_rr_rtup", "c75_part_d14", "c75_part_d58", "c75_k_d2", "c75_opt_adamw", "c75_opt_sgd", "c75_opt_sgdm",
             "c75_opt_rmsprop"]
GRIDS["c75_seq_d58b"] = dict(conditions=C75_SEQ, delays=[5, 6, 7, 8], seeds=list(range(11, 21)), extra=SV)

GRIDS["c75_orthR"] = dict(conditions=[cov_cond(n, N, s) for n, N in C75 for s in ("gru", "orth_nofb")],
                          delays=[1, 2, 3, 4, 5], seeds=S20, extra=SV + ["--receiver_cell", "orth"])

PR_BETA = {(3, 4): "0.041667", (3, 8): "0.020833", (3, 16): "0.010417", (4, 4): "0.020833", (4, 8): "0.010417",
           (4, 16): "0.005208", (5, 4): "0.012500", (5, 8): "0.006250", (5, 16): "0.003125", (7, 4): "0.005952",
           (7, 8): "0.002976", (7, 16): "0.001488"}
for (_k, _r), _b in PR_BETA.items():
    _c = "k5m1" if _k == 5 else f"n{_k}"
    GRIDS[f"pr_k{_k}_r{_r}"] = dict(conditions=[f"seq_{_c}_gru", f"seq_{_c}_orth_nofb"], delays=list(range(1, 7)), seeds=S10,
                                    extra=BASE + ["--entropy", _b])
OPT_LRS = {"sgd": ["0.01", "0.03", "0.1", "0.3", "1"], "sgdm": ["0.001", "0.003", "0.01", "0.03", "0.1"],
           "rmsprop": ["0.0001", "0.0003", "0.001", "0.003"]}
for _o, _lrs in OPT_LRS.items():
    for _lr in _lrs:
        GRIDS[f"opt_sel_{_o}_lr{_lr}"] = dict(conditions=[f"seq_{c}_{s}" for c in ("n4", "k5m1") for s in ("gru", "orth_nofb")],
                                              delays=[1, 2, 3, 4], seeds=[1, 2, 3],
                                              extra=BASE + ["--optimizer", _o, "--lr", _lr])
OPT_MAIN_LR = {"adamw": "0.001", "sgd": "1", "sgdm": "0.1", "rmsprop": "0.003"}
for _o, _lr in OPT_MAIN_LR.items():
    GRIDS[f"opt_main_{_o}"] = dict(conditions=SEQ_GO, delays=D18, seeds=S10, extra=BASE + ["--optimizer", _o, "--lr", _lr])


def command(grid, cond, d, s, root):
    out = os.path.join(root, grid, cond, f"delay{d}_seed{s}.json")
    return out, ["python", "-m", "tankyu.toy.game", "--delay", str(d), "--seed", str(s), "--out", out] \
        + CONDITIONS[cond] + GRIDS[grid]["extra"]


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

GRIDS["n12_orthR"] = dict(conditions=[f"covmp_n{n}k2N12_{s}" for n in (5, 6, 7) for s in ("gru", "orth_nofb")]
                          + [f"covmp_n4k{K}N12_{s}" for K in (3, 4) for s in ("gru", "orth_nofb")],
                          delays=[1, 2, 3], seeds=S20, extra=SV + ["--receiver_cell", "orth"])
_C75_GO = [cov_cond(n, N, s) for n, N in C75 for s in ("gru", "orth_nofb")]
GRIDS["c75_orthR_part_d14"] = dict(conditions=_C75_GO, delays=G1_4, seeds=S20,
                                   extra=SV + ["--reward", "partial", "--receiver_cell", "orth"])
GRIDS["c75_orthR_part_d58"] = dict(conditions=_C75_GO, delays=[5, 6, 7, 8], seeds=S10,
                                   extra=SV + ["--reward", "partial", "--receiver_cell", "orth"])


PT = SV + ["--reward", "partial"]
G1_3 = [1, 2, 3]
GRIDS.update({
    "c75_part_d58b": dict(conditions=C75_SEQ, delays=[5, 6, 7, 8], seeds=list(range(11, 21)), extra=PT),
    "c75_part_stup": dict(conditions=C75_STUP, delays=G1_4, seeds=S20, extra=PT + ["--receiver", "step_tuple"]),
    "c75_part_rtup": dict(conditions=C75_SEQ, delays=G1_4, seeds=S20, extra=PT + ["--receiver", "joint"]),
    "c75_part_rr_seq": dict(conditions=["rr_" + c for c in C75_SEQ], delays=G1_4, seeds=S20, extra=PT),
    "c75_part_rr_stup": dict(conditions=["rr_" + c for c in C75_STUP], delays=G1_4, seeds=S20,
                             extra=PT + ["--receiver", "step_tuple"]),
    "c75_part_rr_rtup": dict(conditions=["rr_" + c for c in C75_SEQ], delays=G1_4, seeds=S20,
                             extra=PT + ["--receiver", "joint"]),
    "cov_n_part": dict(conditions=[f"covmp_n{n}k2N12_{s}" for n in (5, 6, 7) for s in ALL5], delays=G1_3, seeds=S20,
                       extra=PT),
    "cov_k_part": dict(conditions=[f"covmp_n4k{K}N12_{s}" for K in (3, 4) for s in ALL5], delays=G1_3, seeds=S20,
                       extra=PT),
    "c75_k_part": dict(conditions=[f"covmp_n4k{K}N{N}_{s}" for K, N in ((3, 48), (4, 192)) for s in ALL5],
                       delays=G1_3, seeds=S20, extra=PT),
})
for _o, _lr in {"adamw": "0.001", "sgd": "1", "sgdm": "0.1", "rmsprop": "0.003"}.items():
    GRIDS[f"c75_part_opt_{_o}"] = dict(conditions=GRIDS[f"c75_opt_{_o}"]["conditions"], delays=[1], seeds=S10,
                                       extra=PT + ["--optimizer", _o, "--lr", _lr])
PART_GRIDS = ["c75_part_d58b", "c75_part_stup", "c75_part_rtup", "c75_part_rr_seq", "c75_part_rr_stup",
              "c75_part_rr_rtup", "cov_n_part", "cov_k_part", "c75_k_part"] + [f"c75_part_opt_{o}" for o in
                                                                               ("adamw", "sgd", "sgdm", "rmsprop")]


INT_BETAS = ("0", "0.01", "0.03", "0.1", "0.3")
for _b in INT_BETAS:
    GRIDS[f"int_pilot_b{_b}"] = dict(conditions=[cov_cond(5, 19, "orth_nofb")], delays=[4, 5], seeds=list(range(1, 6)),
                                     extra=SV + ["--receiver_cell", "orth", "--intrinsic", "ellip", "--int_beta", _b])
INT_PILOT = [f"int_pilot_b{_b}" for _b in INT_BETAS]
INT_DECAYS = ("0.99", "0.999")
for _dc in INT_DECAYS:
    for _b in INT_BETAS[1:]:
        GRIDS[f"int_pilot_b{_b}_dc{_dc}"] = dict(conditions=[cov_cond(5, 19, "orth_nofb")], delays=[4, 5],
                                                 seeds=list(range(1, 6)),
                                                 extra=GRIDS[f"int_pilot_b{_b}"]["extra"] + ["--int_decay", _dc])
INT_PILOT_DC = [f"int_pilot_b{_b}_dc{_dc}" for _dc in INT_DECAYS for _b in INT_BETAS[1:]]


F12_N = [f"covmp_n{n}k2N12_{s}" for n in (5, 6, 7) for s in ALL5]
F12_K = [f"covmp_n4k{K}N12_{s}" for K in (3, 4) for s in ALL5]
GRIDS["f12_d4"] = dict(conditions=F12_N + F12_K, delays=[4], seeds=S20, extra=SV)
GRIDS["f12_d58"] = dict(conditions=F12_N, delays=[5, 6, 7, 8], seeds=S20, extra=SV)
F12_GRIDS = ["f12_d4", "f12_d58"]
GRIDS["f12_d5k"] = dict(conditions=F12_K, delays=[5], seeds=S20, extra=SV)

GRIDS["f12_part_d45"] = dict(conditions=F12_N + F12_K, delays=[4, 5], seeds=S20, extra=PT)
GRIDS["f12_part_d68"] = dict(conditions=F12_N, delays=[6, 7, 8], seeds=S20, extra=PT)

EXT_SEEDS = list(range(21, 51))
EXT = {
    "x50_all": [("c75_seq_d13", [1, 2, 3]), ("c75_seq_d4", [4]), ("c75_seq_d58b", [5, 6, 7, 8]),
                ("c75_rr_seq", G1_4), ("cov_n", [1, 2, 3]), ("cov_k", [1, 2, 3]),
                ("f12_d4", [4]), ("f12_d58", [5, 6, 7, 8]), ("f12_d5k", [5])],
    "x50_part": [("c75_part_d14", G1_4), ("c75_part_d58b", [5, 6, 7, 8]), ("c75_part_rr_seq", G1_4),
                 ("cov_n_part", G1_3), ("cov_k_part", G1_3), ("f12_part_d45", [4, 5]), ("f12_part_d68", [6, 7, 8])],
}

GRIDS["c75_part_gru_u20k"] = dict(conditions=[c for c in C75_SEQ if c.endswith("_gru")], delays=[1], seeds=S20,
                                  extra=PT + ["--updates", "20000"])


if __name__ == "__main__":
    main()
