import itertools

import numpy as np
import torch

from tankyu.toy.env import attr_names, onehot_tasks, play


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
