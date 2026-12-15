import argparse
import json
import os
import time

import numpy as np
import torch

from tankyu.toy.env import fixed_n_split, no_pair_attrs, play
from tankyu.toy.evaluation import evaluate, interaction_share, positional_probe, topsim
from tankyu.toy.models import RECEIVERS, SENDERS, make_sender, reinit

OPTIMIZERS = {
    "adam": lambda ps, lr: torch.optim.Adam(ps, lr=lr),
    "sgd": lambda ps, lr: torch.optim.SGD(ps, lr=lr),
    "sgdm": lambda ps, lr: torch.optim.SGD(ps, lr=lr, momentum=0.9),
    "rmsprop": lambda ps, lr: torch.optim.RMSprop(ps, lr=lr),
    "adamw": lambda ps, lr: torch.optim.AdamW(ps, lr=lr, weight_decay=0.01),
}


# 1試行の学習と評価、結果を json に書く
def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--n_attr", type=int, default=2, help="number of attributes K")
    p.add_argument("--n", type=int, default=5, help="values per attribute (= symbols and Receiver actions per step)")
    p.add_argument("--delay", type=int, default=1, help="game d >= 1: attribute j is decided at step j * d")
    p.add_argument("--holdout", choices=["fixed_n_mp"], default="fixed_n_mp")
    p.add_argument("--n_train", type=int, default=12, help="number of training tasks")
    p.add_argument("--sender", choices=SENDERS, default="gru")
    p.add_argument("--receiver", choices=list(RECEIVERS), default="auto")
    p.add_argument("--updates", type=int, default=10000)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--hidden", type=int, default=64)
    p.add_argument("--optimizer", choices=list(OPTIMIZERS), default="adam")
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--entropy", type=float, default=0.01)
    p.add_argument("--reward", choices=["all", "partial"], default="all")
    p.add_argument("--receiver_reset_every", type=int, default=0)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--eval_every", type=int, default=500)
    p.add_argument("--out", required=True)
    p.add_argument("--save_models", action="store_true", help="also write <out>.pt (state dicts)")
    args = p.parse_args(argv)
    if args.delay < 1:
        p.error("--delay must be >= 1")
    K, n = args.n_attr, args.n
    ends = [(j + 1) * args.delay for j in range(K)]

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)
    split_info = {}
    train, test = fixed_n_split(n, K, args.n_train, np.random.default_rng([args.seed, n, K, args.n_train, 20261117]),
                                info=split_info)
    sender = make_sender(args.sender, K * n, n, args.hidden)
    receiver = RECEIVERS[args.receiver](n, K, n, args.hidden)
    L = getattr(receiver, "msg_len", None) or ends[-1]
    opt = {id(m): OPTIMIZERS[args.optimizer](m.parameters(), args.lr) for m in (sender, receiver)}
    curve, train_successes = [], []
    resets = 0
    t0 = time.time()
    for step in range(1, args.updates + 1):
        tasks = [train[k] for k in rng.integers(len(train), size=args.batch)]
        o = play(sender, receiver, tasks, n, ends)
        R = o["ok"].all(1).float()
        train_successes.append(int(R.sum()))
        if args.reward == "partial":
            R = o["ok"].float().mean(1)
        adv = R - R.mean()
        losses = {id(sender): -(adv * o["s_logp"]).mean() - args.entropy * o["s_ent"].mean(),
                  id(receiver): -(adv * o["r_logp"]).mean() - args.entropy * o["r_ent"].mean()}
        for m in (sender, receiver):
            opt[id(m)].zero_grad()
            losses[id(m)].backward()
            opt[id(m)].step()
        if args.receiver_reset_every and step % args.receiver_reset_every == 0 \
                and step <= args.updates - args.receiver_reset_every:
            reinit(receiver)
            opt[id(receiver)] = OPTIMIZERS[args.optimizer](receiver.parameters(), args.lr)
            resets += 1
        if step % args.eval_every == 0 or step == args.updates:
            curve.append({"update": step, "seen": evaluate(sender, receiver, train, n, ends, samples=20)["both"],
                          "unseen": evaluate(sender, receiver, test, n, ends, samples=20)["both"] if test else None})

    ts, messages = topsim(sender, n, K, L)
    result = {"args": vars(args), "holdout": args.holdout, "ends": ends, "train_tasks": train, "test_tasks": test,
              "seen": evaluate(sender, receiver, train, n, ends), "unseen": evaluate(sender, receiver, test, n, ends),
              "topsim": ts, "messages": messages,
              "probe": positional_probe(sender, train, test, n, K, L, n),
              "interaction_share": interaction_share(sender, train, n, L),
              "curve": curve, "train_successes": train_successes, "receiver_resets": resets, "seconds": time.time() - t0,
              "split_info": split_info, "coverage": len(train) / n ** K,
              "value_counts": [np.bincount([t[j] for t in train], minlength=n).tolist() for j in range(K)],
              "functional_attrs": no_pair_attrs(train)}
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    if args.save_models:
        torch.save({"sender": sender.state_dict(), "receiver": receiver.state_dict(), "args": vars(args)},
                   args.out[:-5] + ".pt")
    with open(args.out, "w") as f:
        json.dump(result, f, indent=1)
    un = f"{result['unseen']['both']:.2f}" if test else "-"
    print(f"{args.out}: seen={result['seen']['both']:.2f} unseen={un} topsim={ts:.2f} "
          f"interaction={result['interaction_share']:.3f} successes={sum(train_successes)} ({result['seconds']:.0f}s)")


if __name__ == "__main__":
    main()
