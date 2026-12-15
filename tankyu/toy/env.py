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


# 1バッチ分ゲームを行う
def play(sender, receiver, tasks, n, ends, greedy=False):
    x, t = onehot_tasks(tasks, n)
    syms, s_logp, s_ent = sender(x, getattr(receiver, "msg_len", None) or ends[-1], greedy=greedy)
    with torch.nn.utils.parametrize.cached():
        vals, r_logp, r_ent = receiver(syms, ends, greedy=greedy)
    return dict(ok=vals == t, s_logp=s_logp, s_ent=s_ent, r_logp=r_logp, r_ent=r_ent)
