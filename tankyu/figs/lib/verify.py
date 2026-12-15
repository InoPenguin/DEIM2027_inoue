"""Same-seed re-runs of a subset of the paper's toy runs with tankyu/toy/game.py, compared with the original run JSONs.

    python -m tankyu.figs.lib.verify --orig <original results root> [--root results/verify_toy] [--compare_only]

The subset covers every grid, every Sender, K = 2-5, all three held-out rules, the four optimizers and the entropy
grids. A run matches when the learning curve, the rewarded episodes of every update, the training / held-out tasks,
the final seen / unseen accuracies (greedy and sampled), the greedy messages, topsim and the positional probe are
identical, and the interaction share (stored by the original K = 2 script only) agrees to 1e-9.
Writes <root>/verify_report.txt. Run via qsub (scripts/verify_toy.sh)."""
import argparse
import json
import os

import numpy as np

from tankyu.toy.grids import GRIDS, command, run_all

SUBSET = (
    [("seq_count", c, d, 1) for c in GRIDS["seq_count"]["conditions"] for d in (1, 3)]
    + [("seq_count", c, 8, 1) for c in ("seq_n7_gru", "seq_n7_orth_nofb")]
    + [("linctl_main", c, 2, 1) for c in GRIDS["linctl_main"]["conditions"]]
    + [("linctl_prereg", c, 1, 11) for c in GRIDS["linctl_prereg"]["conditions"]]
    + [("a2n3_sum", c, d, 1) for c in GRIDS["a2n3_sum"]["conditions"] for d in (1, 3)]
    + [("a3_tasks", c, 2, 1) for c in GRIDS["a3_tasks"]["conditions"]]
    + [(g, c, 1, 1) for g in ("attr_a4n3", "attr_a5n3") for c in GRIDS[g]["conditions"]]
    + [("rq3_s11_20", c, 1, 11) for c in GRIDS["rq3_s11_20"]["conditions"]]
    + [("rq3_sub18", c, 1, s) for c in GRIDS["rq3_sub18"]["conditions"] for s in (1, 2)]
    + [(g, c, 4, 1) for g in ("e0_seq", "e0001_seq", "e0003_seq") for c in ("seq_n4_gru", "seq_n4_orth_nofb")]
    + [(f"pr_k{k}_r8", c, 4, 1) for k in (3, 4, 5, 7) for c in GRIDS[f"pr_k{k}_r8"]["conditions"]]
    + [(f"opt_main_{o}", c, 1, 1) for o in ("adamw", "sgd", "sgdm", "rmsprop") for c in ("seq_n4_gru", "seq_n4_orth_nofb")]
    + [(g, "seq_n4_gru", 1, 1) for g in ("opt_sel_sgd_lr1", "opt_sel_sgdm_lr0.1", "opt_sel_rmsprop_lr0.003")]
)


def norm(r):
    """The fields compared, in one format for the original scripts (signaling.py stores per-Sender lists) and game.py."""
    lst = lambda v: v[-1] if isinstance(v, list) else v
    topsim = r["topsim"]
    out = {"seen": r["seen"]["both"], "unseen": r["unseen"]["both"], "seen_sampled": r["seen"]["both_sampled"],
           "unseen_sampled": r["unseen"]["both_sampled"], "topsim": float(np.mean(topsim)) if isinstance(topsim, list) else topsim,
           "probe": lst(r["probe"]), "curve": r["curve"], "train_successes": r["train_successes"],
           "train_tasks": [list(t) for t in r["train_tasks"]], "test_tasks": [list(t) for t in r["test_tasks"]],
           "messages": r["messages"]}
    if "unseen_all" in r:
        out["unseen_all"] = r["unseen_all"]["both"]
    return out


def compare(orig, new):
    a, b = norm(orig), norm(new)
    bad = [k for k in a if a[k] != b.get(k)]
    if "interaction_share" in orig:
        x = float(np.mean(orig["interaction_share"]))
        if abs(x - new["interaction_share"]) > 1e-9:
            bad.append(f"interaction_share {x} vs {new['interaction_share']}")
    return bad


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--orig", required=True, help="root of the original runs (<orig>/<grid>/<cond>/delay{d}_seed{s}.json)")
    p.add_argument("--root", default="results/verify_toy")
    p.add_argument("--workers", type=int, default=64)
    p.add_argument("--compare_only", action="store_true")
    a = p.parse_args()
    if not a.compare_only:
        jobs = [command(g, c, d, s, a.root)[1] for g, c, d, s in SUBSET
                if not os.path.exists(command(g, c, d, s, a.root)[0])]
        jobs.sort(key=lambda c: -int(c[c.index("--delay") + 1]) * int(c[c.index("--n_attr") + 1]))
        run_all(jobs, a.workers)
    lines, n_ok, n_run = [], 0, 0
    for g, c, d, s in SUBSET:
        rel = f"{g}/{c}/delay{d}_seed{s}.json"
        fo, fn = os.path.join(a.orig, rel), os.path.join(a.root, rel)
        if not os.path.exists(fn):
            lines.append(f"MISSING new run   {rel}")
            continue
        n_run += 1
        bad = compare(json.load(open(fo)), json.load(open(fn)))
        n_ok += not bad
        lines.append(("identical         " if not bad else "DIFFERENT         ") + rel + ("" if not bad else "  " + "; ".join(bad)))
    lines.insert(0, f"{n_ok} / {len(SUBSET)} runs identical to the originals ({n_run} re-run)")
    os.makedirs(a.root, exist_ok=True)
    open(os.path.join(a.root, "verify_report.txt"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
