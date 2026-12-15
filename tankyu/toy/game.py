import argparse
import itertools
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.utils.parametrize

SENDERS = ("gru", "linear", "spec", "orth", "gru1", "grut")
OPTIMIZERS = {
    "adam": lambda ps, lr: torch.optim.Adam(ps, lr=lr),
    "sgd": lambda ps, lr: torch.optim.SGD(ps, lr=lr),
    "sgdm": lambda ps, lr: torch.optim.SGD(ps, lr=lr, momentum=0.9),
    "rmsprop": lambda ps, lr: torch.optim.RMSprop(ps, lr=lr),
    "adamw": lambda ps, lr: torch.optim.AdamW(ps, lr=lr, weight_decay=0.01),
}


# 属性の名前（json のキー）
def attr_names(K):
    return {1: ["ing"], 2: ["ing", "goal"], 3: ["material", "cook", "goal"]}.get(K, [f"a{j}" for j in range(K)])


# 学習の組み合わせの中に値の対が無い属性
def no_pair_attrs(train):
    K = len(train[0])
    return [j for j in range(K) if len({t[:j] + t[j + 1:] for t in train}) == len(train)]


# 学習と未知の組み合わせの分割（学習 n_train 通り、各属性に値の対を含む、シードだけで決まる）
def fixed_n_split(n, K, n_train, rng, max_iter=200000, info=None):
    assert n <= n_train < n ** K
    restarts = -1
    while True:
        restarts += 1
        tr = np.stack([rng.permutation(np.concatenate([np.tile(np.arange(n), n_train // n),
                                                       rng.choice(n, n_train % n, replace=False)])) for _ in range(K)], 1)
        dup = n_train - len({tuple(r) for r in tr})
        for _ in range(max_iter):
            if dup == 0:
                break
            j = rng.integers(K)
            a, b = rng.choice(n_train, 2, replace=False)
            tr[[a, b], j] = tr[[b, a], j]
            new = n_train - len({tuple(r) for r in tr})
            if new <= dup:
                dup = new
            else:
                tr[[a, b], j] = tr[[b, a], j]
        if dup != 0:
            continue
        swaps = 0
        rows = lambda: [tuple(int(v) for v in r) for r in tr]
        pen = len(no_pair_attrs(rows()))
        for _ in range(max_iter):
            if pen == 0:
                break
            j = rng.integers(K)
            a, b = rng.choice(n_train, 2, replace=False)
            tr[[a, b], j] = tr[[b, a], j]
            swaps += 1
            r = rows()
            new = (n_train - len(set(r))) + (len(no_pair_attrs(r)) if len(set(r)) == n_train else K)
            if new <= pen:
                pen = new
            else:
                tr[[a, b], j] = tr[[b, a], j]
        if pen != 0:
            continue
        if info is not None:
            info.update(restarts=restarts, swaps_for_pairs=swaps)
        train = sorted(tuple(int(v) for v in r) for r in tr)
        return train, [t for t in itertools.product(range(n), repeat=K) if t not in set(train)]


# 課題を one-hot にする
def onehot_tasks(tasks, n):
    t = torch.tensor(tasks)
    return torch.cat([F.one_hot(t[:, j], n) for j in range(t.shape[1])], 1).float(), t


# GRU Sender（gru：前の記号も入力、grut：記号をまとめて出す）
class Sender(nn.Module):

    def __init__(self, n_in, vocab, hidden, feedback=True):
        super().__init__()
        self.vocab, self.feedback = vocab, feedback
        self.embed = nn.Linear(n_in, hidden)
        self.cell = nn.GRUCell(hidden + vocab + 1, hidden)
        self.head = nn.Linear(hidden, vocab)

    def forward(self, task_onehot, steps, greedy=False):
        B = task_onehot.shape[0]
        e = torch.tanh(self.embed(task_onehot))
        h = e
        prev = torch.zeros(B, self.vocab + 1)
        prev[:, -1] = 1
        out, logp, ent, lps = [], torch.zeros(B), torch.zeros(B), []
        for _ in range(steps):
            h = self.cell(torch.cat([e, prev], 1), h)
            dist = torch.distributions.Categorical(logits=self.head(h))
            s = dist.probs.argmax(1) if greedy else dist.sample()
            logp, ent = logp + dist.log_prob(s), ent + dist.entropy()
            out.append(s)
            lps.append(dist.logits)
            if self.feedback:
                prev = F.one_hot(s, self.vocab + 1).float()
        self.last_logprobs = torch.stack(lps, 1)
        return torch.stack(out, 1), logp, ent


# 線形 Sender（linear：制約なし、spec：非拡大、orth：直交）
class LinearSender(nn.Module):

    def __init__(self, n_in, vocab, hidden, kind):
        super().__init__()
        self.vocab, self.kind, self.hidden = vocab, kind, hidden
        self.embed = nn.Linear(n_in, hidden, bias=False)
        self.A = nn.Linear(hidden, hidden, bias=False)
        nn.init.orthogonal_(self.A.weight)
        if kind == "orth":
            torch.nn.utils.parametrizations.orthogonal(self.A)
        elif kind == "spec":
            torch.nn.utils.parametrizations.spectral_norm(self.A)
        elif kind == "linear":
            with torch.no_grad():
                self.A.weight.mul_(0.95)
        else:
            raise ValueError(kind)
        self.head = nn.Linear(hidden, vocab)

    def forward(self, task_onehot, steps, greedy=False):
        B = task_onehot.shape[0]
        h = self.embed(task_onehot)
        Aw = self.A.weight
        out, logp, ent, lps = [], torch.zeros(B), torch.zeros(B), []
        for _ in range(steps):
            dist = torch.distributions.Categorical(logits=self.head(h))
            s = dist.probs.argmax(1) if greedy else dist.sample()
            logp, ent = logp + dist.log_prob(s), ent + dist.entropy()
            out.append(s)
            lps.append(dist.logits)
            h = F.linear(h, Aw)
        self.last_logprobs = torch.stack(lps, 1)
        return torch.stack(out, 1), logp, ent


# 入力1回の GRU Sender
class InputOnceGRUSender(nn.Module):

    def __init__(self, n_in, vocab, hidden):
        super().__init__()
        self.vocab, self.hidden = vocab, hidden
        self.embed = nn.Linear(n_in, hidden, bias=False)
        self.cell = nn.GRUCell(1, hidden)
        self.head = nn.Linear(hidden, vocab)

    def forward(self, task_onehot, steps, greedy=False):
        B = task_onehot.shape[0]
        h = self.embed(task_onehot)
        zero = torch.zeros(B, 1)
        out, logp, ent, lps = [], torch.zeros(B), torch.zeros(B), []
        for _ in range(steps):
            dist = torch.distributions.Categorical(logits=self.head(h))
            s = dist.probs.argmax(1) if greedy else dist.sample()
            logp, ent = logp + dist.log_prob(s), ent + dist.entropy()
            out.append(s)
            lps.append(dist.logits)
            h = self.cell(zero, h)
        self.last_logprobs = torch.stack(lps, 1)
        return torch.stack(out, 1), logp, ent


# Sender の種類名からモデルを作る
def make_sender(kind, n_in, vocab, hidden):
    if kind == "gru":
        return Sender(n_in, vocab, hidden)
    if kind == "grut":
        return Sender(n_in, vocab, hidden, feedback=False)
    if kind == "gru1":
        return InputOnceGRUSender(n_in, vocab, hidden)
    return LinearSender(n_in, vocab, hidden, kind)


# 毎ステップ行動する Receiver（両者逐次）
class Receiver(nn.Module):

    def __init__(self, n, K, vocab, hidden):
        super().__init__()
        self.n, self.K, self.vocab, self.hidden = n, K, vocab, hidden
        self.cell = nn.GRUCell(vocab + 1 + (K - 1) * (n + 2) + n + 1, hidden)
        self.heads = nn.ModuleList([nn.Linear(hidden, n) for _ in range(K)])

    def forward(self, symbols, ends, greedy=False):
        B, n, T = symbols.shape[0], self.n, ends[-1]
        starts = [1] + [e + 1 for e in ends[:-1]]
        h = torch.zeros(B, self.hidden)
        held = [F.one_hot(torch.full((B,), n), n + 2).float() for _ in range(self.K - 1)]
        last = F.one_hot(torch.full((B,), n), n + 1).float()
        logp, ent = torch.zeros(B), torch.zeros(B)
        out = []
        walk_ok, val, j = torch.ones(B, dtype=torch.bool), torch.zeros(B, dtype=torch.long), 0
        for t in range(T + 1):
            h = self.cell(torch.cat([self.observe(symbols, t)] + held + [last], 1), h)
            if t == 0:
                continue
            while t > ends[j]:
                j += 1
            dist = torch.distributions.Categorical(logits=self.heads[j](h))
            a = dist.probs.argmax(1) if greedy else dist.sample()
            logp, ent = logp + dist.log_prob(a), ent + dist.entropy()
            last = F.one_hot(a, n + 1).float()
            if t == starts[j]:
                walk_ok, val = torch.ones(B, dtype=torch.bool), torch.zeros(B, dtype=torch.long)
            if t < ends[j]:
                walk_ok = walk_ok & (a == 0)
            else:
                val = a
            if t == ends[j]:
                v = torch.where(walk_ok & (val < n), val, torch.full_like(val, -1))
                out.append(v)
                if j < self.K - 1:
                    held[j] = F.one_hot(torch.where(v >= 0, v, torch.full_like(v, n + 1)), n + 2).float()
        return torch.stack(out, 1), logp, ent

    def observe(self, symbols, t):
        B = symbols.shape[0]
        return F.one_hot(symbols[:, t - 1] if t > 0 else torch.full((B,), self.vocab), self.vocab + 1).float()


# 記号の組を最初に1回だけ見る Receiver（Sender がタプルの条件）
class TupleStepReceiver(Receiver):

    def __init__(self, n, K, vocab, hidden):
        nn.Module.__init__(self)
        self.n, self.K, self.vocab, self.hidden = n, K, vocab, hidden
        self.msg_len = K
        self.cell = nn.GRUCell(K * (vocab + 1) + (K - 1) * (n + 2) + n + 1, hidden)
        self.heads = nn.ModuleList([nn.Linear(hidden, n) for _ in range(K)])

    def observe(self, symbols, t):
        B, K = symbols.shape[0], self.K
        if t == 1:
            return torch.cat([F.one_hot(symbols[:, j], self.vocab + 1).float() for j in range(K)], 1)
        return F.one_hot(torch.full((B, K), self.vocab), self.vocab + 1).float().reshape(B, -1)


# 全記号を読んでから全属性を一度に答える Receiver（Receiver がタプルの条件）
class JointReceiver(Receiver):

    def forward(self, symbols, ends, greedy=False):
        B, n, K = symbols.shape[0], self.n, self.K
        h = torch.zeros(B, self.hidden)
        held = [F.one_hot(torch.full((B,), n), n + 2).float() for _ in range(K - 1)]
        last = F.one_hot(torch.full((B,), n), n + 1).float()
        for t in range(symbols.shape[1] + 1):
            seen = F.one_hot(symbols[:, t - 1] if t > 0 else torch.full((B,), self.vocab), self.vocab + 1).float()
            h = self.cell(torch.cat([seen] + held + [last], 1), h)
        logp, ent, out = torch.zeros(B), torch.zeros(B), []
        for j in range(K):
            dist = torch.distributions.Categorical(logits=self.heads[j](h))
            a = dist.probs.argmax(1) if greedy else dist.sample()
            logp, ent = logp + dist.log_prob(a), ent + dist.entropy()
            out.append(a)
        return torch.stack(out, 1), logp, ent


RECEIVERS = {"auto": Receiver, "joint": JointReceiver, "step_tuple": TupleStepReceiver}


# 1バッチ分ゲームを行う
def play(sender, receiver, tasks, n, ends, greedy=False):
    x, t = onehot_tasks(tasks, n)
    syms, s_logp, s_ent = sender(x, getattr(receiver, "msg_len", None) or ends[-1], greedy=greedy)
    with torch.nn.utils.parametrize.cached():
        vals, r_logp, r_ent = receiver(syms, ends, greedy=greedy)
    return dict(ok=vals == t, s_logp=s_logp, s_ent=s_ent, r_logp=r_logp, r_ent=r_ent)


# 既知・未知の課題の正解率
def evaluate(sender, receiver, tasks, n, ends, samples=200):
    if not tasks:
        return None
    res = {}
    with torch.no_grad():
        ok = play(sender, receiver, tasks, n, ends, greedy=True)["ok"]
        res["both"] = ok.all(1).float().mean().item()
        for j, nm in enumerate(attr_names(len(ends))):
            res[nm] = ok[:, j].float().mean().item()
        st = play(sender, receiver, tasks * samples, n, ends)
        res["both_sampled"] = st["ok"].all(1).float().mean().item()
    return res


# topsim（記号列の距離と課題の距離の順位相関）と、課題ごとの記号列
def topsim(sender, n, K, steps):
    from scipy.stats import spearmanr
    tasks = list(itertools.product(range(n), repeat=K))
    with torch.no_grad():
        syms, _, _ = sender(onehot_tasks(tasks, n)[0], steps, greedy=True)
    syms = syms.numpy()
    T = np.array(tasks)
    a = np.concatenate([(T[x + 1:] != T[x]).sum(1) for x in range(len(tasks))])
    m = np.concatenate([(syms[x + 1:] != syms[x]).sum(1) for x in range(len(tasks))])
    rho = spearmanr(a, m).correlation
    return float(rho) if rho == rho else 0.0, {",".join(map(str, t)): syms[i].tolist() for i, t in enumerate(tasks)}


# 位置プローブ
def positional_probe(sender, train, test, n, K, steps, vocab, samples=200, alpha=0.5):
    with torch.no_grad():
        xs, ts = onehot_tasks(train * samples, n)
        ms, _, _ = sender(xs, steps)
        if test:
            xh, th = onehot_tasks(test * samples, n)
            mh, _, _ = sender(xh, steps)
    out = {}
    for k, name in enumerate(attr_names(K)):
        logt = np.full((n, steps, vocab), alpha)
        lab, msg = ts[:, k].numpy(), ms.numpy()
        for p in range(steps):
            np.add.at(logt[:, p, :], (lab, msg[:, p]), 1)
        logt = np.log(logt / logt.sum(2, keepdims=True))

        def acc(mm, y):
            score = sum(logt[:, p, mm[:, p]].T for p in range(steps))
            return float((score.argmax(1) == y).mean())
        out[name] = {"seen": acc(msg, lab), "unseen": acc(mh.numpy(), th[:, k].numpy()) if test else None}
    return out


# 交互作用率
def interaction_share(sender, train, n, steps):
    with torch.no_grad():
        sender(onehot_tasks(train, n)[0], steps, greedy=True)
        L = sender.last_logprobs.numpy()
    L = L - L.mean(2, keepdims=True)
    T = np.array(train)
    X = np.concatenate([np.eye(n)[T[:, 0]]] + [np.eye(n)[T[:, j]][:, 1:] for j in range(1, T.shape[1])], 1)
    Y = L.reshape(len(train), -1)
    coef, *_ = np.linalg.lstsq(X, Y, rcond=None)
    res, tot = ((Y - X @ coef) ** 2).sum(), ((Y - Y.mean(0)) ** 2).sum()
    return float(res / tot) if tot > 1e-12 else 0.0


# パラメータを初期化し直す（Receiver reset）
def reinit(module):
    for m in module.modules():
        if hasattr(m, "reset_parameters") and m is not module:
            m.reset_parameters()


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
