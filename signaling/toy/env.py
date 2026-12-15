import itertools

import numpy as np
import torch
import torch.nn.functional as F
import torch.nn.utils.parametrize


# 属性の名前（json のキー）
def attr_names(K):
    return {1: ["ing"], 2: ["ing", "goal"], 3: ["material", "cook", "goal"]}.get(K, [f"a{j}" for j in range(K)])


# 学習の組み合わせの中に値の対が無い属性
def no_pair_attrs(train):
    K = len(train[0])
    return [j for j in range(K) if len({t[:j] + t[j + 1:] for t in train}) == len(train)]


# 学習と未知の組み合わせの分割（学習 n_train 通り、各属性に値の対を含む、シードだけで決まる）
def fixed_n_split(n, K, n_train, rng, max_iter=200000):
    assert n <= n_train < n ** K
    while True:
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
        rows = lambda: [tuple(int(v) for v in r) for r in tr]
        pen = len(no_pair_attrs(rows()))
        for _ in range(max_iter):
            if pen == 0:
                break
            j = rng.integers(K)
            a, b = rng.choice(n_train, 2, replace=False)
            tr[[a, b], j] = tr[[b, a], j]
            r = rows()
            new = (n_train - len(set(r))) + (len(no_pair_attrs(r)) if len(set(r)) == n_train else K)
            if new <= pen:
                pen = new
            else:
                tr[[a, b], j] = tr[[b, a], j]
        if pen != 0:
            continue
        train = sorted(tuple(int(v) for v in r) for r in tr)
        return train, [t for t in itertools.product(range(n), repeat=K) if t not in set(train)]


# 課題を one-hot にする
def onehot_tasks(tasks, n):
    t = torch.tensor(tasks)
    return torch.cat([F.one_hot(t[:, j], n) for j in range(t.shape[1])], 1).float(), t


# Receiver の番：記号を1つずつ見て毎ステップ行動する。属性 j はステップ ends[j] で決め、それまでは待つ（行動 0）
def receive(receiver, symbols, n, ends, greedy=False):
    B, K, vocab, T = symbols.shape[0], len(ends), receiver.vocab, ends[-1]
    starts = [1] + [e + 1 for e in ends[:-1]]
    h = torch.zeros(B, receiver.hidden)
    held = [F.one_hot(torch.full((B,), n), n + 2).float() for _ in range(K - 1)]
    last = F.one_hot(torch.full((B,), n), n + 1).float()
    logp, ent = torch.zeros(B), torch.zeros(B)
    out = []
    walk_ok, val, j = torch.ones(B, dtype=torch.bool), torch.zeros(B, dtype=torch.long), 0
    for t in range(T + 1):
        sym = F.one_hot(symbols[:, t - 1] if t > 0 else torch.full((B,), vocab), vocab + 1).float()
        h = receiver.update(h, torch.cat([sym] + held + [last], 1))
        if t == 0:
            continue
        while t > ends[j]:
            j += 1
        a, lp, en = receiver.act(h, j, greedy)
        logp, ent = logp + lp, ent + en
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
            if j < K - 1:
                held[j] = F.one_hot(torch.where(v >= 0, v, torch.full_like(v, n + 1)), n + 2).float()
    return torch.stack(out, 1), logp, ent


# 1バッチ分ゲームを行う：Sender が課題を見て記号列を出し、Receiver がそれを見て行動し、属性ごとの正誤を返す
def play(sender, receiver, tasks, n, ends, greedy=False):
    x, t = onehot_tasks(tasks, n)
    syms, s_logp, s_ent = sender(x, ends[-1], greedy=greedy)
    with torch.nn.utils.parametrize.cached():
        vals, r_logp, r_ent = receive(receiver, syms, n, ends, greedy)
    return dict(ok=vals == t, s_logp=s_logp, s_ent=s_ent, r_logp=r_logp, r_ent=r_ent)


# 報酬（全か無か：すべての属性が正しいとき 1、部分報酬：正しい属性の割合）
def reward(ok, kind="all"):
    return ok.all(1).float() if kind == "all" else ok.float().mean(1)
