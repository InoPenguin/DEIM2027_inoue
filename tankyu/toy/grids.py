"""The toy-model run grids of the paper, and a parallel runner.

    python -m tankyu.toy.grids --grid seq_count,linctl_main [--root results/toy] [--workers 64]
                               [--only COND,...] [--delays 1,2] [--seeds 1,2]

Each run is one process of tankyu/toy/game.py; results land in <root>/<grid>/<condition>/delay{d}_seed{s}.json (the
layout the original runs used, Graph/2026-10-04/toy_signaling/ in tankyu2026). Finished runs are skipped, so a grid
can be split over several jobs or resumed. Run via qsub (scripts/train.sh), never on the login node.

Grid names and condition names are those of the original runs (tankyu2026 tankyu/toy/run_grid.py), with only the
conditions the paper uses. Common settings (all grids): REINFORCE, batch 256, 10,000 updates, hidden 64, Adam lr 1e-3,
entropy 0.01, evaluation every 500 updates -- except where a grid says otherwise.

Conditions
  seq_{c}_{s}        K = 2, held-out (k, (k+2) mod n); c = n3 / n4 / k5m1 (n = 5) / n7
  a2n3sum_{s}        K = 2, n = 3, held-out sum = 0 (mod 3)
  a{K}n3_{s}         K = 3, 4, 5, n = 3, held-out sum = 0 (mod 3)
  a4n3sub18_{s}      K = 4, n = 3, held-out sum = 0, trained on 18 of the 54 other tasks
  cov_n{n}k{K}N{N}_{s} K attributes, n values, trained on N tasks drawn per seed (--holdout fixed_n), held-out = all
                     the others (2026-11-17)
  covmp_n{n}k{K}N12_{s} the same with N = 12 and >= 1 minimal pair per attribute (--holdout fixed_n_mp, B.3, 2026-11-18)
  k1_{c}_{s}         K = 1 (one attribute), n = 3 / 4 / 5 / 7 as c, no held-out task (--holdout none; RQ1, 2026-11-19)
  s = gru / lin_nofb (linear) / spec_nofb (non-expansive linear) / orth_nofb (orthogonal) / gru1 (input-once GRU;
      also a2n3sum_gru1, a3n3_gru1, a4n3_gru1)
Delay 0 (--delay 0) is the no-delay game (tankyu/toy/game.py, ZeroDelayReceiver); grids mix_* use --receiver (mixed games).
"""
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
for _K in (2, 3, 4):  # input-once GRU on RQ3 (2026-11-17)
    CONDITIONS[f"a{_K}n3sum_gru1" if _K == 2 else f"a{_K}n3_gru1"] = ["--n_attr", str(_K), "--n", "3", "--holdout", "sum",
                                                                      "--sender", "gru1"]
for _s in RQ3:
    CONDITIONS[f"a4n3sub18_{_s}"] = ["--n_attr", "4", "--n", "3", "--holdout", "sum_subset", "--n_train", "18",
                                     "--sender", SENDER_OF[_s]]

ALL5 = ALL4 + ("gru1",)
for _n in (4, 5, 6, 7):  # fixed number of training tasks (2026-11-17)
    for _K in (2, 3, 4):
        for _N in (8, 10, 12):
            for _s in ALL5:
                CONDITIONS[f"cov_n{_n}k{_K}N{_N}_{_s}"] = ["--n_attr", str(_K), "--n", str(_n), "--holdout", "fixed_n",
                                                         "--n_train", str(_N), "--sender", SENDER_OF[_s]]

for _n, _K in ((4, 2), (5, 2), (6, 2), (7, 2), (4, 3), (4, 4)):  # B.3 (2026-11-18): N = 12 + a minimal pair per attribute
    for _s in ALL5:
        CONDITIONS[f"covmp_n{_n}k{_K}N12_{_s}"] = ["--n_attr", str(_K), "--n", str(_n), "--holdout", "fixed_n_mp",
                                                  "--n_train", "12", "--sender", SENDER_OF[_s]]

for _c, _n in NCELL.items():  # K = 1 (2026-11-19)
    for _s in ALL5:
        CONDITIONS[f"k1_{_c}_{_s}"] = ["--n_attr", "1", "--n", str(_n), "--holdout", "none", "--sender", SENDER_OF[_s]]

for _c, _n in NCELL.items():  # vocabulary 2n instead of n (2026-11-20): enough words for one word per value per attribute
    for _s in ALL5:
        CONDITIONS[f"voc2n_{_c}_{_s}"] = CONDITIONS[f"seq_{_c}_{_s}"] + ["--vocab", str(2 * _n)]


# large n (2026-11-21, report_1121 A): K = 2, n = 10 / 15 / 20, held-out (k, (k+2) mod n), V = n (seq_) and 2n (voc2n_)
NBIG = {"n10": 10, "n15": 15, "n20": 20}
for _c, _n in NBIG.items():
    for _s in ("gru", "orth_nofb", "grut"):
        CONDITIONS[f"seq_{_c}_{_s}"] = ["--n_attr", "2", "--n", str(_n), "--holdout", "diag", "--sender", SENDER_OF[_s]]
        CONDITIONS[f"voc2n_{_c}_{_s}"] = CONDITIONS[f"seq_{_c}_{_s}"] + ["--vocab", str(2 * _n)]
CONDITIONS["voc2n_n7_grut"] = CONDITIONS["seq_n7_grut"] + ["--vocab", "14"]
for _c, _n in NCELL.items():  # vocabulary n^2 (2026-11-24): one signal could name every task (no pressure to combine)
    for _s in ALL5:
        CONDITIONS[f"vocsq_{_c}_{_s}"] = CONDITIONS[f"seq_{_c}_{_s}"] + ["--vocab", str(_n * _n)]
# Receiver reset (2026-11-21, report_1121 B): the setting of the original seq_rreset grid (tankyu2026 run_grid.py):
# reinitialise the Receiver + its Adam every 2500 updates (3 resets in 10,000 updates)
for _c in list(NCELL) + list(NBIG):
    for _s in ALL5 + ("grut",):
        if f"seq_{_c}_{_s}" in CONDITIONS:
            CONDITIONS[f"rr_{_c}_{_s}"] = CONDITIONS[f"seq_{_c}_{_s}"] + ["--receiver_reset_every", "2500"]

# K at a fixed coverage of 75 % (2026-11-22, report_1122 exp. 3): n = 4, K = 3 (48 of 64), K = 4 (192 of 256), B.3 split
for _K, _N in ((3, 48), (4, 192)):
    for _s in ALL5:
        CONDITIONS[f"covmp_n4k{_K}N{_N}_{_s}"] = ["--n_attr", str(_K), "--n", "4", "--holdout", "fixed_n_mp",
                                                 "--n_train", str(_N), "--sender", SENDER_OF[_s]]

# coverage fixed, n varied (2026-11-24, report_1124 coverage_n_fixed): K = 2, N = n_train nearest to coverage x n^2,
# B.3 split (fixed_n_mp); N = n (25 %, n = 4) admits no minimal pair, so that cell uses fixed_n (no pair condition).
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
COV_REUSE = {(4, 12), (5, 12), (7, 12)}  # = cov_n (B.3)


def cov_cond(n, N, s):
    return f"{'covfix' if N == n else 'covmp'}_n{n}k2N{N}_{s}"


BASE = ["--updates", "10000", "--eval_every", "500"]
SEQ_GO = [f"seq_{c}_{s}" for c in ("n3", "n4", "n7", "k5m1") for s in ("gru", "orth_nofb")]
D18, S10 = list(range(1, 9)), list(range(1, 11))
S20, NC4 = list(range(1, 21)), ("n3", "n4", "k5m1", "n7")
NC7 = NC4 + ("n10", "n15", "n20")

GRIDS = {
    # ---- 2026-11-26 partial reward (0.5 per right attribute, --reward partial) over the layout of fig_delay_from0:
    # K = 2, n = 3, 4, 5, 7, five Senders, d = 0 (no-delay game) - 3 seeds 1-20, d = 4-8 seeds 1-10. The GRU / orth
    # cells of n = 4, 5, d = 0-4 repeat e4_part / e2a_d1 (same arguments: a reproduction check).
    "e6_part_d03": dict(conditions=[f"seq_{c}_{s}" for c in NC4 for s in ALL5], delays=[0, 1, 2, 3], seeds=S20,
                        extra=BASE + ["--save_models", "--reward", "partial"]),
    "e6_part_d48": dict(conditions=[f"seq_{c}_{s}" for c in NC4 for s in ALL5], delays=[4, 5, 6, 7, 8], seeds=S10,
                        extra=BASE + ["--save_models", "--reward", "partial"]),
    # ---- 2026-11-26 partial reward at coverage 90 % (the covlv90 tasks: --holdout fixed_n_mp, N = 14 / 22 / 32 / 44 for
    # n = 4 / 5 / 6 / 7), five Senders, d = 0-3 seeds 1-20, d = 4-8 seeds 1-10
    "e7_part90_d03": dict(conditions=[cov_cond(n, N, s) for n, N in COVLEVEL[90].items() for s in ALL5],
                          delays=[0, 1, 2, 3], seeds=S20, extra=BASE + ["--save_models", "--reward", "partial"]),
    "e7_part90_d48": dict(conditions=[cov_cond(n, N, s) for n, N in COVLEVEL[90].items() for s in ALL5],
                          delays=[4, 5, 6, 7, 8], seeds=S10, extra=BASE + ["--save_models", "--reward", "partial"]),
    # ---- 2026-11-27: all-or-nothing reward at coverage 90 %, d = 4-8, seeds 1-10 (continues covlv90, d = 0-3; the pair
    # of e7_part90_d48), same flags as covlv90
    "e7_all90_d48": dict(conditions=[cov_cond(n, N, s) for n, N in COVLEVEL[90].items() for s in ALL5],
                         delays=[4, 5, 6, 7, 8], seeds=S10, extra=BASE),
    # ---- report_1124 (2026-11-24) vocabulary V = n^2, the voc2n_d03 layout (V = n: d0_seq / original; V = 2n: voc2n_d03)
    "vocsq_d03": dict(conditions=[f"vocsq_{c}_{s}" for c in ("n3", "n4", "k5m1", "n7") for s in ALL5],
                      delays=[0, 1, 2, 3], seeds=S20, extra=BASE + ["--save_models"]),
    # ---- report_1124 (2026-11-24) coverage fixed, n = 4-7, d = 0-3, five Senders, seeds 1-20 (cells of cov_n reused)
    **{f"covlv{lv}": dict(conditions=[cov_cond(n, N, s) for n, N in COVLEVEL[lv].items() if (n, N) not in COV_REUSE
                                      for s in ALL5], delays=[0, 1, 2, 3], seeds=S20, extra=BASE)
       for lv in (75, 50, 25, 90)},
    # ---- report_1124 (2026-11-24): Receiver reset for (2) (tuple Sender + every-step Receiver), d = 1, n = 3-7, five
    # Senders (GRU = the tuple GRU grut; the others compute the same symbols); no-reset baseline = mix_tuple_step / e1_mix2
    "rr_mix2": dict(conditions=[f"rr_{c}_{s}" for c in NC4 for s in ("grut", "gru1", "lin_nofb", "spec_nofb", "orth_nofb")],
                    delays=[1], seeds=S20, extra=BASE + ["--save_models", "--receiver", "step_tuple"]),
    # ---- report_1123 (2026-11-23): both tuple with delay, K = 2, n = 4, 5, seeds 1-20, rewards all / partial.
    # Both tuple d = 0 = d0_grut / d0_seq orth (all), e2a_d0 (partial). Receiver-only tuple (--receiver joint):
    # d = 1 = d0_seq (all) / e4_part d = 0 (partial), GRU all d = 2-4 = mix_step_joint; the rest below.
    "e5_tw": dict(conditions=[f"seq_{c}_{s}" for c in ("n4", "k5m1") for s in ("grut", "orth_nofb")],
                  delays=[1, 2, 3, 4], seeds=S20, extra=BASE + ["--save_models", "--receiver", "tuple_walk"]),
    "e5_tw_n37": dict(conditions=["seq_n3_grut", "seq_n7_grut"], delays=[1, 2, 3, 4], seeds=S20,
                      extra=BASE + ["--save_models", "--receiver", "tuple_walk"]),  # fig_mix_delay columns n = 3, 7
    "e5_tw_part": dict(conditions=[f"seq_{c}_{s}" for c in ("n4", "k5m1") for s in ("grut", "orth_nofb")],
                       delays=[1, 2, 3, 4], seeds=S20,
                       extra=BASE + ["--save_models", "--receiver", "tuple_walk", "--reward", "partial"]),
    "e5_joint": dict(conditions=[f"seq_{c}_orth_nofb" for c in ("n4", "k5m1")], delays=[2, 3, 4], seeds=S20,
                     extra=BASE + ["--save_models", "--receiver", "joint"]),
    "e5_joint_part": dict(conditions=[f"seq_{c}_{s}" for c in ("n4", "k5m1") for s in ("gru", "orth_nofb")],
                          delays=[2, 3, 4], seeds=S20,
                          extra=BASE + ["--save_models", "--receiver", "joint", "--reward", "partial"]),
    # ---- report_1122 (2026-11-22)
    # exp. 1: (2) d = 1, tuple Sender (symbols computed as the sequential version, handed over together at step 1) +
    # every-step Receiver, for the Senders without symbol feedback ((1) for them = d0_seq, the same computation)
    "e1_mix2": dict(conditions=[f"seq_{c}_{s}" for c in NC4 for s in ("gru1", "lin_nofb", "spec_nofb", "orth_nofb")],
                    delays=[1], seeds=S20, extra=BASE + ["--save_models", "--receiver", "step_tuple"]),
    # exp. 2: stronger learning signal; (a) --reward partial, (b) --receiver_loss ce; (1) d = 0 tuple, (4) d = 1
    "e2a_d0": dict(conditions=[f"seq_{c}_{s}" for c in NC7 for s in ("grut", "orth_nofb")], delays=[0], seeds=S20,
                   extra=BASE + ["--save_models", "--reward", "partial"]),
    "e2a_d1": dict(conditions=[f"seq_{c}_{s}" for c in NC7 for s in ("gru", "orth_nofb")], delays=[1], seeds=S20,
                   extra=BASE + ["--save_models", "--reward", "partial"]),
    "e2b_d0": dict(conditions=[f"seq_{c}_{s}" for c in NC7 for s in ("grut", "orth_nofb")], delays=[0], seeds=S20,
                   extra=BASE + ["--save_models", "--receiver_loss", "ce"]),
    "e2b_d1": dict(conditions=[f"seq_{c}_{s}" for c in NC7 for s in ("gru", "orth_nofb")], delays=[1], seeds=S20,
                   extra=BASE + ["--save_models", "--receiver_loss", "ce"]),
    # exp. 3: n = 4, coverage 75 % for K = 3, 4
    "e3_cov": dict(conditions=[f"covmp_n4k{K}N{N}_{s}" for K, N in ((3, 48), (4, 192)) for s in ALL5], delays=[0, 1, 3],
                   seeds=S20, extra=BASE + ["--save_models"]),
    # exp. 4: reward content vs delay, n = 4, 5; partial at the end (d = 1 is e2a_d1) and per-phase rewards
    "e4_part": dict(conditions=[f"seq_{c}_{s}" for c in ("n4", "k5m1") for s in ("gru", "orth_nofb")],
                    delays=[0, 2, 3, 4], seeds=S20, extra=BASE + ["--save_models", "--reward", "partial"]),
    "e4_stage": dict(conditions=[f"seq_{c}_{s}" for c in ("n4", "k5m1") for s in ("gru", "orth_nofb")],
                     delays=[1, 2, 3, 4], seeds=S20, extra=BASE + ["--save_models", "--reward", "stage"]),
    "e4_base": dict(conditions=[f"seq_{c}_{s}" for c in ("n4", "k5m1") for s in ("gru", "orth_nofb")],
                    delays=[4], seeds=list(range(11, 21)), extra=BASE + ["--save_models"]),
    # report_1121 B: Receiver reset, n = 3-7, seeds 1-20; baselines = d0_grut / d0_seq / the original d = 1 runs
    "rr_d0t": dict(conditions=[f"rr_{c}_grut" for c in NC4], delays=[0], seeds=S20, extra=BASE + ["--save_models"]),
    "rr_d0s": dict(conditions=[f"rr_{c}_{s}" for c in NC4 for s in ALL5], delays=[0], seeds=S20,
                   extra=BASE + ["--save_models"]),
    "rr_d1": dict(conditions=[f"rr_{c}_{s}" for c in NC4 for s in ALL5], delays=[1], seeds=S20,
                  extra=BASE + ["--save_models"]),
    # port check: the original seq_rreset_smoke (600 updates, reset every 200, d = 2, seed 1)
    "rr_smoke": dict(conditions=[f"seq_{c}_{s}" for c in NC4 for s in ("gru", "orth_nofb")], delays=[2], seeds=[1],
                     extra=["--updates", "600", "--eval_every", "100", "--receiver_reset_every", "200"]),
    # report_1121 A: large n, V = n / 2n; (1) tuple GRU d = 0, (3) sequential Sender d = 0, (4) d = 1
    "big_d0t": dict(conditions=[f"{v}_{c}_grut" for c in NBIG for v in ("seq", "voc2n")] + ["voc2n_n7_grut"],
                    delays=[0], seeds=S20, extra=BASE + ["--save_models"]),
    "big_d0s": dict(conditions=[f"{v}_{c}_{s}" for c in NBIG for v in ("seq", "voc2n") for s in ("gru", "orth_nofb")],
                    delays=[0], seeds=S20, extra=BASE + ["--save_models"]),
    "big_d1": dict(conditions=[f"{v}_{c}_{s}" for c in NBIG for v in ("seq", "voc2n") for s in ("gru", "orth_nofb")],
                   delays=[1], seeds=S20, extra=BASE + ["--save_models"]),
    # report_1121 B on large n (V = n), GRU / orthogonal (+ tuple GRU at d = 0)
    "rrbig_d0": dict(conditions=[f"rr_{c}_{s}" for c in NBIG for s in ("grut", "gru", "orth_nofb")], delays=[0],
                     seeds=S20, extra=BASE + ["--save_models"]),
    "rrbig_d1": dict(conditions=[f"rr_{c}_{s}" for c in NBIG for s in ("gru", "orth_nofb")], delays=[1], seeds=S20,
                     extra=BASE + ["--save_models"]),
    # K = 2, GRU / orthogonal, d = 1-8, seeds 1-10: RQ1 / RQ2 (fig_rq2_delay, tables 1-2), phase diagram f14.
    # Models saved for the eigen-angle analysis of the orthogonal A (C3).
    "seq_count": dict(conditions=SEQ_GO, delays=D18, seeds=S10, extra=BASE + ["--save_models"]),
    # the same for the linear and non-expansive linear Senders
    "linctl_main": dict(conditions=[f"seq_{c}_{s}" for c in ("n3", "n4", "k5m1", "n7") for s in ("lin_nofb", "spec_nofb")],
                        delays=D18, seeds=S10, extra=BASE),
    # preregistered replication: all four Senders, d = 1-3, NEW seeds 11-20 (frozen test: tankyu/figs/lib/analysis.py prereg)
    "linctl_prereg": dict(conditions=[f"seq_{c}_{s}" for c in ("n3", "n4", "k5m1", "n7") for s in ALL4],
                          delays=[1, 2, 3], seeds=list(range(11, 21)), extra=BASE + ["--save_models"]),
    # input-once GRU Sender (2026-11-16): the fig_rq2_delay setting for n = 4, 5, d = 1-3, seeds 1-20
    "gru1_s1_20": dict(conditions=["seq_n4_gru1", "seq_k5m1_gru1"], delays=[1, 2, 3], seeds=list(range(1, 21)),
                       extra=BASE + ["--save_models"]),
    # input-once GRU on every toy condition the paper runs the GRU Sender in (2026-11-17), same settings as that GRU:
    # K = 2 n = 3, 7, d = 1-3, seeds 1-20 (table 2, fig 4; n = 4, 5 are gru1_s1_20)
    "gru1_seq_s1_20": dict(conditions=["seq_n3_gru1", "seq_n7_gru1"], delays=[1, 2, 3], seeds=list(range(1, 21)),
                           extra=BASE + ["--save_models"]),
    # phase diagram f14: K = 2, n = 3, 4, 5, 7, d = 4-8, seeds 1-10 (d = 1-3 from the two grids above)
    "gru1_seq_d48": dict(conditions=[f"seq_{c}_gru1" for c in ("n3", "n4", "k5m1", "n7")], delays=[4, 5, 6, 7, 8],
                         seeds=S10, extra=BASE + ["--save_models"]),
    # optimizers (T6): SGD lr 1 (opt_main_sgd), d = 1
    "gru1_opt_sgd": dict(conditions=[f"seq_{c}_gru1" for c in ("n3", "n4", "k5m1", "n7")], delays=[1], seeds=S10,
                         extra=BASE + ["--optimizer", "sgd", "--lr", "1"]),
    # RQ3: n = 3, held-out sum = 0, K = 2, 3, 4, d = 1-3, seeds 1-20 (= the per-K grids + rq3_s11_20)
    "gru1_rq3": dict(conditions=["a2n3sum_gru1", "a3n3_gru1", "a4n3_gru1"], delays=[1, 2, 3], seeds=list(range(1, 21)),
                     extra=BASE),
    # d >= 4 failure analysis (2026-11-17): seq_count / linctl_main re-run with the same command and seed, models kept
    # (final + every 1000 updates) for tankyu/toy/fail_analysis.py; d = 1, 3 are the succeeding comparison
    "fail_seq": dict(conditions=[f"seq_{c}_{s}" for c in ("n4", "k5m1") for s in ("gru", "orth_nofb")],
                     delays=[1, 3, 4, 5, 6], seeds=S10, extra=BASE + ["--save_models", "--save_every", "1000"]),
    "fail_lin": dict(conditions=[f"seq_{c}_{s}" for c in ("n4", "k5m1") for s in ("lin_nofb", "spec_nofb")],
                     delays=[4, 5, 6], seeds=S10, extra=BASE + ["--save_models", "--save_every", "1000"]),
    # no-delay game (2026-11-17): K = 2, n = 3, 4, 5, 7, held-out (k, (k+2) mod n), all five Senders, d = 0, seeds 1-20
    # vocabulary V = 2n (2026-11-20): the d0_seq / phase-diagram setting with --vocab 2n, all five Senders,
    # d = 0-3 seeds 1-20, d = 4-8 seeds 1-10 (the k1_d03 / k1_d48 layout)
    "voc2n_d03": dict(conditions=[f"voc2n_{c}_{s}" for c in ("n3", "n4", "k5m1", "n7") for s in ALL5], delays=[0, 1, 2, 3],
                      seeds=list(range(1, 21)), extra=BASE + ["--save_models"]),
    "voc2n_d48": dict(conditions=[f"voc2n_{c}_{s}" for c in ("n3", "n4", "k5m1", "n7") for s in ALL5],
                      delays=[4, 5, 6, 7, 8], seeds=S10, extra=BASE + ["--save_models"]),
    "d0_seq": dict(conditions=[f"seq_{c}_{s}" for c in ("n3", "n4", "k5m1", "n7") for s in ALL5], delays=[0],
                   seeds=list(range(1, 21)), extra=BASE + ["--save_models"]),
    # d = 0 with the tuple GRU (2026-11-20): the message (m_1, m_2) drawn at once, no feedback of the Sender's symbols
    "d0_grut": dict(conditions=[f"seq_{c}_grut" for c in ("n3", "n4", "k5m1", "n7")], delays=[0],
                    seeds=list(range(1, 21)), extra=BASE + ["--save_models"]),
    # fixed number N of training tasks, pilot (2026-11-17): n = 4, K = 2 (16 tasks), N = 8, 10, 12, d = 0, 1,
    # GRU / linear / orthogonal, seeds 1-10. Rule fixed before the runs: N = the smallest N at which the orthogonal
    # Sender at d = 1 succeeds (seen >= .9) in >= 5 of 10 runs; N = 12 if none does.
    # mixed games (2026-11-20), K = 2, seeds 1-20: (B) tuple Sender (grut, K symbols at once) + every-step Receiver that
    # sees the tuple at step 1 only; (C) every-step Sender (gru, K d symbols) + one joint Receiver decision at step T.
    # (C) at d = 1 is d0_seq gru exactly, so it starts at d = 2.
    "mix_tuple_step": dict(conditions=[f"seq_{c}_grut" for c in ("n3", "n4", "k5m1", "n7")], delays=[1, 2, 3, 4],
                           seeds=list(range(1, 21)), extra=BASE + ["--save_models", "--receiver", "step_tuple"]),
    "mix_step_joint": dict(conditions=[f"seq_{c}_gru" for c in ("n3", "n4", "k5m1", "n7")], delays=[2, 3, 4],
                           seeds=list(range(1, 21)), extra=BASE + ["--save_models", "--receiver", "joint"]),
    "cov_pre": dict(conditions=[f"cov_n4k2N{N}_{s}" for N in (8, 10, 12) for s in RQ3], delays=[0, 1], seeds=S10,
                    extra=BASE),
    # B.3 (2026-11-18): N = 12 training tasks per seed (B.1 rule), every value present, counts balanced, and >= 1 minimal
    # pair per attribute (--holdout fixed_n_mp); held-out = all the others. d = 0-3, all five Senders, seeds 1-20.
    "cov_n": dict(conditions=[f"covmp_n{n}k2N12_{s}" for n in (4, 5, 6, 7) for s in ALL5], delays=[0, 1, 2, 3],
                  seeds=list(range(1, 21)), extra=BASE),
    "cov_k": dict(conditions=[f"covmp_n4k{K}N12_{s}" for K in (3, 4) for s in ALL5], delays=[0, 1, 2, 3],
                  seeds=list(range(1, 21)), extra=BASE),
    # reward delay that matters for learning (2026-11-18): K = 2, n = 4, 5, held-out (k, (k+2) mod n), d = 0-4, all five
    # Senders, seeds 1-10. disc*: REINFORCE with gamma^(T-t) on the action at step t; a2c: value heads + GAE
    # (gamma .99, lambda .95, value coefficient .5). gamma = 1 is the existing runs (d0_seq, seq_count, linctl_main, ...).
    **{f"disc{g.replace('0.', '')}": dict(conditions=[f"seq_{c}_{s}" for c in ("n4", "k5m1") for s in ALL5],
                                          delays=[0, 1, 2, 3, 4], seeds=S10, extra=BASE + ["--gamma", g])
       for g in ("0.9", "0.95", "0.8")},
    "a2c": dict(conditions=[f"seq_{c}_{s}" for c in ("n4", "k5m1") for s in ALL5], delays=[0, 1, 2, 3, 4], seeds=S10,
                extra=BASE + ["--algo", "a2c", "--gamma", "0.99", "--gae_lambda", "0.95", "--value_coef", "0.5"]),
    # K = 1 (RQ1, 2026-11-19): one attribute, n = 3, 4, 5, 7, all n tasks trained and evaluated, all five Senders;
    # d = 0-3 seeds 1-20 (as d0_seq / table 2), d = 4-8 seeds 1-10 (as the phase diagram f14). Models kept as d0_seq.
    "k1_d03": dict(conditions=[f"k1_{c}_{s}" for c in ("n3", "n4", "k5m1", "n7") for s in ALL5], delays=[0, 1, 2, 3],
                   seeds=list(range(1, 21)), extra=BASE + ["--save_models"]),
    "k1_d48": dict(conditions=[f"k1_{c}_{s}" for c in ("n3", "n4", "k5m1", "n7") for s in ALL5], delays=[4, 5, 6, 7, 8],
                   seeds=S10, extra=BASE + ["--save_models"]),
    # RQ3 (fig_rq3_attributes): n = 3, held-out sum = 0 for every K
    "a2n3_sum": dict(conditions=[f"a2n3sum_{s}" for s in ("gru", "lin_nofb", "spec_nofb", "orth_nofb")],
                     delays=[1, 2, 3], seeds=S10, extra=BASE),
    "a3_tasks": dict(conditions=[f"a3n3_{s}" for s in RQ3], delays=[1, 2, 3, 4], seeds=S10, extra=BASE),
    "attr_a4n3": dict(conditions=[f"a4n3_{s}" for s in RQ3], delays=[1, 2, 3, 4], seeds=S10, extra=BASE),
    "attr_a5n3": dict(conditions=[f"a5n3_{s}" for s in RQ3], delays=[1, 2, 3, 4], seeds=S10, extra=BASE),
    # RQ3 with seeds 11-20 (K = 2-4)
    "rq3_s11_20": dict(conditions=[f"{c}_{s}" for c in ("a2n3sum", "a3n3", "a4n3") for s in RQ3], delays=[1, 2, 3],
                       seeds=list(range(11, 21)), extra=BASE),
    # K = 4 trained on 18 tasks (= the K = 3 training-set size)
    "rq3_sub18": dict(conditions=[f"a4n3sub18_{s}" for s in RQ3], delays=[1, 2, 3], seeds=S10, extra=BASE),
    # entropy below 0.01 at d >= 4 (A3): beta = 0 / 0.001 / 0.003
    "e0_seq": dict(conditions=SEQ_GO, delays=D18, seeds=S10, extra=BASE + ["--entropy", "0"]),
    "e0001_seq": dict(conditions=SEQ_GO, delays=D18, seeds=S10, extra=BASE + ["--entropy", "0.001"]),
    "e0003_seq": dict(conditions=SEQ_GO, delays=D18, seeds=S10, extra=BASE + ["--entropy", "0.003"]),
}
# ---- 2026-11-28: every paper experiment redone at coverage 75 % (K = 2, n = 4-7, N = 12 / 19 / 27 / 37, B.3 split
# --holdout fixed_n_mp; the split depends on the seed only). New delay d = game d - 1, so game d 1-8 = new d 0-7.
# Conditions: c75 cond = cov_cond(n, N, s); the tuple GRU (grut) for the Sender-tuple game; rr_ = Receiver reset.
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
    # both sequential (standard game): game d 1-3 re-runs cov_n / covlv75 (same command + --save_models, checked
    # identical), game d 4 seeds 1-20, game d 5-8 seeds 1-10
    "c75_seq_d13": dict(conditions=C75_SEQ, delays=[1, 2, 3], seeds=S20, extra=SV),
    "c75_seq_d4": dict(conditions=C75_SEQ, delays=[4], seeds=S20, extra=SV),
    "c75_seq_d58": dict(conditions=C75_SEQ, delays=[5, 6, 7, 8], seeds=S10, extra=SV),
    # Sender tuple (--receiver step_tuple; GRU = tuple GRU) / Receiver tuple (--receiver joint), game d 1-4
    "c75_stup": dict(conditions=C75_STUP, delays=G1_4, seeds=S20, extra=SV + ["--receiver", "step_tuple"]),
    "c75_rtup": dict(conditions=C75_SEQ, delays=G1_4, seeds=S20, extra=SV + ["--receiver", "joint"]),
    # Receiver reset (every 2500 updates, 3 resets) on the three conditions, game d 1-4
    "c75_rr_seq": dict(conditions=["rr_" + c for c in C75_SEQ], delays=G1_4, seeds=S20, extra=SV),
    "c75_rr_stup": dict(conditions=["rr_" + c for c in C75_STUP], delays=G1_4, seeds=S20,
                        extra=SV + ["--receiver", "step_tuple"]),
    "c75_rr_rtup": dict(conditions=["rr_" + c for c in C75_SEQ], delays=G1_4, seeds=S20,
                        extra=SV + ["--receiver", "joint"]),
    # partial reward, both sequential: game d 1-4 seeds 1-20, game d 5-8 seeds 1-10
    "c75_part_d14": dict(conditions=C75_SEQ, delays=G1_4, seeds=S20, extra=SV + ["--reward", "partial"]),
    "c75_part_d58": dict(conditions=C75_SEQ, delays=[5, 6, 7, 8], seeds=S10, extra=SV + ["--reward", "partial"]),
    # RQ2: n = 4, K = 3 (48 of 64) / 4 (192 of 256), game d 2 (e3_cov has game d 0, 1, 3)
    "c75_k_d2": dict(conditions=[f"covmp_n4k{K}N{N}_{s}" for K, N in ((3, 48), (4, 192)) for s in ALL5], delays=[2],
                     seeds=S20, extra=SV),
})
# table 4 (optimizers) at coverage 75 %, game d 1, seeds 1-10, the lr of OPT_MAIN_LR; GRU / linear / non-expansive /
# orthogonal with all four, the input-once GRU with SGD only (Adam = c75_seq_d13)
for _o, _lr in {"adamw": "0.001", "sgd": "1", "sgdm": "0.1", "rmsprop": "0.003"}.items():
    GRIDS[f"c75_opt_{_o}"] = dict(conditions=[cov_cond(n, N, s) for n, N in C75
                                              for s in ALL4 + (("gru1",) if _o == "sgd" else ())],
                                  delays=[1], seeds=S10, extra=SV + ["--optimizer", _o, "--lr", _lr])
C75_GRIDS = ["c75_seq_d13", "c75_seq_d4", "c75_seq_d58", "c75_stup", "c75_rtup", "c75_rr_seq", "c75_rr_stup",
             "c75_rr_rtup", "c75_part_d14", "c75_part_d58", "c75_k_d2", "c75_opt_adamw", "c75_opt_sgd", "c75_opt_sgdm",
             "c75_opt_rmsprop"]
# 2026-11-29: seeds 11-20 of c75_seq_d58 (game d 5-8 = new d 4-7), so the phase diagram has 20 runs in every cell
GRIDS["c75_seq_d58b"] = dict(conditions=C75_SEQ, delays=[5, 6, 7, 8], seeds=list(range(11, 21)), extra=SV)

# 2026-12-01: orthogonal Receiver (--receiver_cell orth, tankyu/toy/game.py LinearCell) x Sender GRU / orthogonal, both
# sequential, coverage 75 %, n = 4-7, game d 1-5 (new d 0-4), seeds 1-20. The GRU-Receiver cells of the 2 x 2 are
# c75_seq_d13 / c75_seq_d4 / c75_seq_d58(+b) (same arguments without --receiver_cell).
GRIDS["c75_orthR"] = dict(conditions=[cov_cond(n, N, s) for n, N in C75 for s in ("gru", "orth_nofb")],
                          delays=[1, 2, 3, 4, 5], seeds=S20, extra=SV + ["--receiver_cell", "orth"])

# preregistered entropy window beta = V0 / rho, V0 = 1 / (k (k - 1)), rho = 4, 8, 16, d = 1-6 (A3)
PR_BETA = {(3, 4): "0.041667", (3, 8): "0.020833", (3, 16): "0.010417", (4, 4): "0.020833", (4, 8): "0.010417",
           (4, 16): "0.005208", (5, 4): "0.012500", (5, 8): "0.006250", (5, 16): "0.003125", (7, 4): "0.005952",
           (7, 8): "0.002976", (7, 16): "0.001488"}
for (_k, _r), _b in PR_BETA.items():
    _c = "k5m1" if _k == 5 else f"n{_k}"
    GRIDS[f"pr_k{_k}_r{_r}"] = dict(conditions=[f"seq_{_c}_gru", f"seq_{_c}_orth_nofb"], delays=list(range(1, 7)), seeds=S10,
                                    extra=BASE + ["--entropy", _b])
# optimizers: (1) lr selection on n = 4, 5, d = 1-4, seeds 1-3 (rule: best mean SEEN accuracy, ties within .01 -> smaller
# lr); (2) the seq_count grid with the selected lr. AdamW keeps Adam's lr 1e-3.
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
        if grid in EXT:  # seed extension: runs of the listed grids written into their own folders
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
    # longest first (cost ~ total steps x n), so a walltime cut hits short runs; reruns skip finished ones
    def cost(c):
        a = {c[i]: c[i + 1] for i in range(3, len(c) - 1) if c[i].startswith("--")}
        return -max(int(a["--delay"]), 1) * int(a["--n_attr"]) * (1 + int(a["--n"]) / 10)
    return sorted(jobs, key=cost)


def run_all(jobs, workers):
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

    def run(cmd):
        # claim (2026-11-24): several jobs (debug-g / small-g) may work on one grid; a run is claimed by an exclusive
        # <out>.claim file and skipped by the others while the claim is younger than 45 min (runs take < 15 min)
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

# 2026-12-01: the 12-training-combination cells of RQ2 (cov_n / cov_k, B.3 split) with the orthogonal Receiver, Sender GRU
# / orthogonal, game d 1-3 (new d 0-2), seeds 1-20. n = 4, K = 2, N = 12 is coverage 75 %: that cell is in c75_orthR.
GRIDS["n12_orthR"] = dict(conditions=[f"covmp_n{n}k2N12_{s}" for n in (5, 6, 7) for s in ("gru", "orth_nofb")]
                          + [f"covmp_n4k{K}N12_{s}" for K in (3, 4) for s in ("gru", "orth_nofb")],
                          delays=[1, 2, 3], seeds=S20, extra=SV + ["--receiver_cell", "orth"])
# 2026-12-02: partial reward with the orthogonal Receiver (Sender GRU / orthogonal, coverage 75 %, n = 4-7); the same
# delays and seeds as the GRU-Receiver cells c75_part_d14 (game d 1-4, seeds 1-20) / c75_part_d58 (5-8, seeds 1-10).
_C75_GO = [cov_cond(n, N, s) for n, N in C75 for s in ("gru", "orth_nofb")]
GRIDS["c75_orthR_part_d14"] = dict(conditions=_C75_GO, delays=G1_4, seeds=S20,
                                   extra=SV + ["--reward", "partial", "--receiver_cell", "orth"])
GRIDS["c75_orthR_part_d58"] = dict(conditions=_C75_GO, delays=[5, 6, 7, 8], seeds=S10,
                                   extra=SV + ["--reward", "partial", "--receiver_cell", "orth"])


# 2026-12-02: partial reward (--reward partial) for every paper figure / table, in case partial becomes the paper's
# default. Each grid = its all-or-nothing counterpart with only the reward changed (same conditions, delays, seeds);
# c75_part_d14 / c75_part_d58 (both sequential) already exist. RQ2 uses game d 1-3 (new d 0-2) only.
PT = SV + ["--reward", "partial"]
G1_3 = [1, 2, 3]
GRIDS.update({
    "c75_part_d58b": dict(conditions=C75_SEQ, delays=[5, 6, 7, 8], seeds=list(range(11, 21)), extra=PT),  # phase, 20 seeds
    "c75_part_stup": dict(conditions=C75_STUP, delays=G1_4, seeds=S20, extra=PT + ["--receiver", "step_tuple"]),
    "c75_part_rtup": dict(conditions=C75_SEQ, delays=G1_4, seeds=S20, extra=PT + ["--receiver", "joint"]),
    "c75_part_rr_seq": dict(conditions=["rr_" + c for c in C75_SEQ], delays=G1_4, seeds=S20, extra=PT),
    "c75_part_rr_stup": dict(conditions=["rr_" + c for c in C75_STUP], delays=G1_4, seeds=S20,
                             extra=PT + ["--receiver", "step_tuple"]),
    "c75_part_rr_rtup": dict(conditions=["rr_" + c for c in C75_SEQ], delays=G1_4, seeds=S20,
                             extra=PT + ["--receiver", "joint"]),
    # RQ2 fixed 12 training tasks: n = 5, 6, 7 (n = 4, N = 12 is coverage 75 % = c75_part_d14) and n = 4, K = 3, 4
    "cov_n_part": dict(conditions=[f"covmp_n{n}k2N12_{s}" for n in (5, 6, 7) for s in ALL5], delays=G1_3, seeds=S20,
                       extra=PT),
    "cov_k_part": dict(conditions=[f"covmp_n4k{K}N12_{s}" for K in (3, 4) for s in ALL5], delays=G1_3, seeds=S20,
                       extra=PT),
    # RQ2 coverage 75 %, n = 4, K = 3 (48) / 4 (192) (all-or-nothing: e3_cov + c75_k_d2)
    "c75_k_part": dict(conditions=[f"covmp_n4k{K}N{N}_{s}" for K, N in ((3, 48), (4, 192)) for s in ALL5],
                       delays=G1_3, seeds=S20, extra=PT),
})
for _o, _lr in {"adamw": "0.001", "sgd": "1", "sgdm": "0.1", "rmsprop": "0.003"}.items():  # table 4
    GRIDS[f"c75_part_opt_{_o}"] = dict(conditions=GRIDS[f"c75_opt_{_o}"]["conditions"], delays=[1], seeds=S10,
                                       extra=PT + ["--optimizer", _o, "--lr", _lr])
PART_GRIDS = ["c75_part_d58b", "c75_part_stup", "c75_part_rtup", "c75_part_rr_seq", "c75_part_rr_stup",
              "c75_part_rr_rtup", "cov_n_part", "cov_k_part", "c75_k_part"] + [f"c75_part_opt_{o}" for o in
                                                                               ("adamw", "sgd", "sgdm", "rmsprop")]


# 2026-12-02: novelty bonus of the Receiver (--intrinsic, tankyu/toy/game.py), Phase 1 pilot: Sender / Receiver orth,
# coverage 75 %, n = 5, game d 4, 5 (new d 3, 4), --intrinsic ellip, beta 0 / 0.01 / 0.03 / 0.1 / 0.3, seeds 1-5. The
# runs without bonus are c75_orthR (same command without --intrinsic).
INT_BETAS = ("0", "0.01", "0.03", "0.1", "0.3")
for _b in INT_BETAS:
    GRIDS[f"int_pilot_b{_b}"] = dict(conditions=[cov_cond(5, 19, "orth_nofb")], delays=[4, 5], seeds=list(range(1, 6)),
                                     extra=SV + ["--receiver_cell", "orth", "--intrinsic", "ellip", "--int_beta", _b])
INT_PILOT = [f"int_pilot_b{_b}" for _b in INT_BETAS]
# 2026-12-03: the global bonus fell to < 1e-3 by update 200 in smoke_intrinsic (decay 1), so the pilot adds decay
# 0.99 / 0.999 of S per update (beta 0 is the same at any decay, so not repeated): 4 x 2 x 10 = 80 runs
INT_DECAYS = ("0.99", "0.999")
for _dc in INT_DECAYS:
    for _b in INT_BETAS[1:]:
        GRIDS[f"int_pilot_b{_b}_dc{_dc}"] = dict(conditions=[cov_cond(5, 19, "orth_nofb")], delays=[4, 5],
                                                 seeds=list(range(1, 6)),
                                                 extra=GRIDS[f"int_pilot_b{_b}"]["extra"] + ["--int_decay", _dc])
INT_PILOT_DC = [f"int_pilot_b{_b}_dc{_dc}" for _dc in INT_DECAYS for _b in INT_BETAS[1:]]


# 2026-12-03: RQ2 / RQ1 with 12 training combinations (teacher's comment: fix the training set, coverage falls with n
# and K). Same conditions and split as cov_n / cov_k (B.3, the split depends on the seed only). f12_d4: game d 4 (new
# d 3) for n = 5-7 (K = 2) and K = 3, 4 (n = 4); f12_d58: game d 5-8 (new d 4-7) for n = 5-7, the phase diagram.
# n = 4, K = 2, N = 12 is the 75 % cell (c75_seq_d4 / d58 / d58b). Five Senders, seeds 1-20.
F12_N = [f"covmp_n{n}k2N12_{s}" for n in (5, 6, 7) for s in ALL5]
F12_K = [f"covmp_n4k{K}N12_{s}" for K in (3, 4) for s in ALL5]
GRIDS["f12_d4"] = dict(conditions=F12_N + F12_K, delays=[4], seeds=S20, extra=SV)
GRIDS["f12_d58"] = dict(conditions=F12_N, delays=[5, 6, 7, 8], seeds=S20, extra=SV)
F12_GRIDS = ["f12_d4", "f12_d58"]
# 2026-12-05: RQ2 main figure up to new d 4 (all-or-nothing): K = 3, 4 at game d 5 were missing (n side is f12_d58).
# 2 x 5 x 20 = 200 runs.
GRIDS["f12_d5k"] = dict(conditions=F12_K, delays=[5], seeds=S20, extra=SV)

# 2026-12-03: RQ2 with 12 training combinations under the partial reward, extended to new d 3, 4 (game d 4, 5): the
# cells of cov_n_part / cov_k_part (game d 1-3). n = 4, K = 2 is c75_part_d14 / c75_part_d58 + d58b. 1,000 runs.
GRIDS["f12_part_d45"] = dict(conditions=F12_N + F12_K, delays=[4, 5], seeds=S20, extra=PT)
# 2026-12-04: phase diagram with 12 training combinations and the partial reward needs new d 5-7 for n = 5-7 (900 runs)
GRIDS["f12_part_d68"] = dict(conditions=F12_N, delays=[6, 7, 8], seeds=S20, extra=PT)

# 2026-12-08: the paper's figures with 50 seeds (both reward versions). Seeds 21-50 of every grid the figures read, with
# the same arguments, written into the grid's own folder (game d 5-8 into the *_d58b folders, which hold seeds 11-).
# --grid x50_all / x50_part; (grid, game delays). (445 + 410) conditions x delays, x 30 seeds = 25,650 runs.
EXT_SEEDS = list(range(21, 51))
EXT = {
    "x50_all": [("c75_seq_d13", [1, 2, 3]), ("c75_seq_d4", [4]), ("c75_seq_d58b", [5, 6, 7, 8]),
                ("c75_rr_seq", G1_4), ("cov_n", [1, 2, 3]), ("cov_k", [1, 2, 3]),
                ("f12_d4", [4]), ("f12_d58", [5, 6, 7, 8]), ("f12_d5k", [5])],
    "x50_part": [("c75_part_d14", G1_4), ("c75_part_d58b", [5, 6, 7, 8]), ("c75_part_rr_seq", G1_4),
                 ("cov_n_part", G1_3), ("cov_k_part", G1_3), ("f12_part_d45", [4, 5]), ("f12_part_d68", [6, 7, 8])],
}

# 2026-12-11: GRU Sender at new d = 0 does not reach L4 (partial reward, coverage 75 %): is it under-trained?
# c75_part_d14's GRU cells at game d 1, seeds 1-20, 20,000 updates instead of 10,000 (the later --updates wins;
# the first 10,000 updates repeat the original runs, so the curve up to 10,000 must equal c75_part_d14's). 80 runs.
GRIDS["c75_part_gru_u20k"] = dict(conditions=[c for c in C75_SEQ if c.endswith("_gru")], delays=[1], seeds=S20,
                                  extra=PT + ["--updates", "20000"])


if __name__ == "__main__":
    main()
