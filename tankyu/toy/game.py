"""Delayed signaling game (toy model of the paper) with K task attributes and an every-step Receiver.

Game
  * task = (a_1, ..., a_K), each value in 0..n-1. The Sender sees the concatenated one-hots; the Receiver sees none.
  * The Sender emits one of V symbols per step (V = n in every paper run). The Receiver sees the symbol sent at step t
    from step t + 1 on (a start token at step 0).
  * The Receiver acts at EVERY step 1..T, T = K * d (n actions per step). Attribute j occupies steps (j-1)d+1 .. jd:
    the right action is 0 ("walk") on its first d - 1 steps and the attribute's value on its last step. Any wrong step
    makes that attribute wrong. After phase j the Receiver also sees what it has done so far (value / not yet / junk).
  * One shared reward: 1 only if every attribute is right. The episode ends at T whatever happened.
  * Independent Sender and Receiver, REINFORCE with a batch-mean baseline + entropy bonus (coefficient --entropy),
    one optimizer each (--optimizer, --lr), batch 256, 10,000 updates.

No-delay game (--delay 0; ZeroDelayReceiver, added 2026-11-17)
  * The Sender is unchanged and emits K symbols (the message length of d = 1).
  * The Receiver reads the whole message first (start token, m_1, ..., m_K: the same GRU and inputs as the every-step
    Receiver, with its 'done so far' / previous-action inputs held at "none") and then outputs all K actions at once,
    one n-way head per attribute on the final state. There are no walk steps and no step at which it acts on a part of
    the message.
  * Reward, held-out tasks, vocabulary and training are those of the delayed game.

Mixed games (--receiver, added 2026-11-20; K = 2 bridge between the no-delay game and the delayed game, d >= 1)
  * --receiver joint (Sender delayed, Receiver tuple): the Sender emits one symbol per step over T = K d steps as in
    the delayed game; the Receiver is the ZeroDelayReceiver: it reads all T symbols and outputs the K actions at once at
    step T (no walk steps). At d = 1 this is the d = 0 game exactly (same message length K, same Receiver).
  * --receiver step_tuple (Sender tuple, Receiver delayed): the Sender emits K symbols (m_1, ..., m_K) as one message
    at step 0 (use --sender grut for a message drawn at once); the every-step Receiver (TupleStepReceiver) sees the
    whole tuple at step 1 only (K symbol slots, all "none" at every other step) and acts at steps 1..T = K d with the
    walk steps of the delayed game, so it has to keep the message in memory for up to T - 1 steps.
  * --receiver tuple_walk (both tuple, 2026-11-23): Sender as step_tuple; TupleWalkReceiver: the walk steps of the
    delayed game at the same steps (T = K d), no action at the per-phase decision steps, all K values at once at T.
  * --receiver auto (default): ZeroDelayReceiver at d = 0, the every-step Receiver otherwise (unchanged).

Learning rules (--algo, --gamma; added 2026-11-18). Clock: the Sender emits at steps 0..T-1, the Receiver acts at steps
1..T (d = 0: its one joint decision at step T = K), and the one reward R arrives at step T.
  * reinforce, --gamma 1 (default): the original rule; every log-prob is weighted by R - mean_batch(R).
  * reinforce, --gamma < 1: the action at step t is weighted by G_t - mean_batch(G_t) = gamma^(T-t) (R - mean(R))
    (the batch-mean baseline of G_t, as in the original rule). The entropy bonus is not discounted.
  * a2c: each agent gets a value head (ValueHead: an MLP on its own policy state, detached, so the policy networks get
    only the actor gradient); advantages by GAE (--gamma, --gae_lambda) over that agent's action steps; loss = actor +
    --value_coef x MSE(V, A + V) - entropy bonus, in the agent's own optimizer.

Held-out tasks (--holdout)
  diag        K = 2 only: (k, (k + 2) mod n), n of the n^2 tasks
  sum         sum_j a_j = 0 (mod n): n^(K-1) of the n^K tasks
  sum_subset  held-out = "sum"; training = --n_train of the other tasks, every value equally often, no attribute a
              function of the others (drawn per seed); the unused tasks are scored as "unseen_all"
  fixed_n     training = --n_train tasks drawn per (seed, n, K, n_train) -- the same for every Sender and d -- with every
              value of every attribute in it and the counts of each attribute's values as equal as possible
              (floor or ceil of n_train / n); held-out = ALL the other tasks (added 2026-11-17)
  fixed_n_mp  fixed_n plus: every attribute has >= 1 minimal pair (two training tasks differing only in it) (2026-11-18)
  none        no held-out task: training and evaluation on all n^K tasks; the default for K = 1 (2026-11-19). The
              unseen accuracy, the probe's unseen part and the curve's "unseen" are null; topsim is 0 for K = 1 (every
              pair of distinct tasks differs in the one attribute, so the rank correlation is undefined)

Single attribute (--n_attr 1, 2026-11-19): the same game with one phase. Message length d (d = 0: 1 symbol), the
Receiver acts at steps 1..d (walk on 1..d-1, the value at d) and has no 'done so far' input; the Sender's input is the
n-way one-hot of the value. Everything else (vocabulary V = n, hidden 64, REINFORCE, Adam, entropy, batch, updates) is
the K = 2 setting.

Senders (--sender)
  gru     GRU over [task embedding; previous symbol]
  linear  h_0 = W x, h_{t+1} = A h_t, logits_t = U h_t + c (A unconstrained, initialised 0.95 x orthogonal)
  spec    the same with the spectral norm of A held at 1 (non-expansive linear)
  orth    the same with A orthogonal (torch orthogonal parametrization)
  gru1    input-once GRU: h_0 = W x and logits_t = U h_t + c as the linear Senders, h_{t+1} = GRUCell(no input, h_t)
          (added 2026-11-16; not one of the original runs)
  grut    tuple GRU: the GRU Sender with its previous-symbol input held at the start token, so the symbols of a message
          are drawn independently given the task (the message is a tuple, not a sequence conditioned on its own
          symbols). Same parameters, initialisation and random draws as gru (added 2026-11-20 for d = 0)

Receiver cell (--receiver_cell, added 2026-11-30)
  gru     (default) the Receiver's state is a GRUCell over its per-step inputs (unchanged)
  orth    orthogonal linear Receiver, the mirror of the orthogonal Sender: z_0 = V u_0, z_t = B z_{t-1} + V u_t,
          logits = H_j z_t + c_j (the unchanged per-phase heads), B orthogonal (torch orthogonal parametrization,
          orthogonal init), V linear without bias, no non-linearity; u_t = the GRU Receiver's inputs (symbol one-hot,
          'done so far', own previous action). The logits at step t are a sum of one term per input step,
          sum_k H_j B^(t-k) V u_k + c_j: every symbol read adds its own contribution (additive reading).
  linear  the same with B unconstrained (init 0.95 x orthogonal); spec: spectral norm of B held at 1
  Works with every --receiver (the cell replaces the GRUCell; inputs, heads, game and training are unchanged).

Novelty bonus of the Receiver (--intrinsic, added 2026-12-02; every-step Receiver, d >= 1, undiscounted REINFORCE)
  * ellip: b_t = phi_t^T C^-1 phi_t, phi_t = the Receiver cell's state z_t / h_t (detached), C = lambda I + S, S = sum
    of phi phi^T of every state so far (decayed by --int_decay per update); the bonus of a batch uses C before it.
    ellip_ep: C restarts in every episode (E3B). count: 1 / sqrt(N + 1) of the prefix (m_1, a_1, ..., m_t).
  * The Receiver's action at step t gets beta * b_{t+1} (the state it leads to; nothing for the last action); its
    return = R + the intrinsic rewards-to-go, baseline = the batch mean per step. The Sender keeps R - mean(R).
  * --intrinsic none (default) runs the code path above unchanged; the JSON gets "intrinsic_log" (mean extrinsic /
    intrinsic return and the bonus per step position, per --eval_every window) otherwise.

Each run writes one JSON (seen / unseen accuracy, topographic similarity, positional probe, interaction share, learning
curve, rewarded episodes per update) and, with --save_models, the state dicts next to it (<out>.pt).

This module merges the two scripts the paper's runs were made with (tankyu/toy/signaling.py --receiver_action seq for
K = 2 / diag, tankyu/toy/signaling3.py otherwise, tankyu2026 working tree of 2026-11-15). Parameter creation, the order of
random draws and the final evaluations are kept, so a run with the same arguments reproduces the original run exactly
(tankyu/figs/lib/verify.py checks this against the original JSONs).
"""
import argparse
import itertools
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.utils.parametrize  # noqa: F401  (parametrize.cached in play)

SENDERS = ("gru", "linear", "spec", "orth", "gru1", "grut")
# names the original scripts stored in args["sender_arch"]
ARCH_NAME = {"gru": "gru", "linear": "stateful_linear_nofb", "spec": "stateful_linear_spec_nofb",
             "orth": "stateful_linear_orth_nofb"}
OPTIMIZERS = {
    "adam": lambda ps, lr: torch.optim.Adam(ps, lr=lr),
    "sgd": lambda ps, lr: torch.optim.SGD(ps, lr=lr),
    "sgdm": lambda ps, lr: torch.optim.SGD(ps, lr=lr, momentum=0.9),
    "rmsprop": lambda ps, lr: torch.optim.RMSprop(ps, lr=lr),
    "adamw": lambda ps, lr: torch.optim.AdamW(ps, lr=lr, weight_decay=0.01),
}


def attr_names(K):
    return {1: ["ing"], 2: ["ing", "goal"], 3: ["material", "cook", "goal"]}.get(K, [f"a{j}" for j in range(K)])


# ---------------------------------------------------------------- task split
def task_split(n, K, holdout):
    tasks = list(itertools.product(range(n), repeat=K))
    if holdout == "none":
        return tasks, []
    if holdout == "diag":
        assert K == 2
        held = {(k, (k + 2) % n) for k in range(n)}
    elif holdout == "sum":
        held = {t for t in tasks if sum(t) % n == 0}
    else:
        raise ValueError(holdout)
    return [t for t in tasks if t not in held], sorted(held)


def split_penalty(train, test):
    """0 iff the training tasks are distinct, disjoint from the held-out ones and no attribute is a function of the
    others (for every j two training tasks differ only in attribute j)."""
    K = len(train[0])
    pen = len(train) - len(set(train)) + len(test) - len(set(test)) + len(set(train) & set(test))
    for j in range(K):
        vals = {}
        for t in train:
            vals.setdefault(t[:j] + t[j + 1:], set()).add(t[j])
        pen += all(len(v) == 1 for v in vals.values())
    return pen


def sum_subset_split(n, K, n_train, rng, max_iter=200000):
    """Held-out = the "sum" set; n_train training tasks from the rest with balanced values, then random within-column
    swaps that never raise split_penalty."""
    _, test = task_split(n, K, "sum")
    assert n_train % n == 0 and n_train <= n ** K - len(test)
    while True:
        tr = np.stack([rng.permutation(np.tile(np.arange(n), n_train // n)) for _ in range(K)], 1)
        pen = split_penalty([tuple(int(v) for v in r) for r in tr], test)
        for _ in range(max_iter):
            if pen == 0:
                return sorted(tuple(int(v) for v in r) for r in tr), test
            j = rng.integers(K)
            a, b = rng.choice(n_train, 2, replace=False)
            tr[[a, b], j] = tr[[b, a], j]
            new = split_penalty([tuple(int(v) for v in r) for r in tr], test)
            if new <= pen:
                pen = new
            else:
                tr[[a, b], j] = tr[[b, a], j]


def no_pair_attrs(train):
    """Attributes j with no minimal pair on the training tasks: no two of them differ only in attribute j (j is then a
    function of the other attributes on the training set)."""
    K = len(train[0])
    return [j for j in range(K) if len({t[:j] + t[j + 1:] for t in train}) == len(train)]


def fixed_n_split(n, K, n_train, rng, max_iter=200000, min_pair=False, info=None):
    """n_train distinct training tasks; each attribute's column holds every value floor(n_train / n) times plus
    n_train mod n distinct values once more (drawn), shuffled; duplicate tasks are removed by within-column swaps
    (which keep every column's counts). Held-out = all the other n^K - n_train tasks.
    min_pair (holdout fixed_n_mp, 2026-11-18): also every attribute has >= 1 minimal pair on the training tasks; while
    some attribute has none, the within-column swaps go on (accepted if duplicates + attributes without a pair do not
    rise). A draw that already satisfies it is returned unchanged, so it equals the fixed_n split. Column counts are
    kept by every swap. info (dict): gets 'restarts' (fresh draws after the first) and 'swaps_for_pairs'."""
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
        if min_pair:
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


def msg_steps(ends):
    """Message length: T = K d for the delayed game, K for d = 0 (ends = [0] * K)."""
    return ends[-1] if ends[-1] > 0 else len(ends)


def onehot_tasks(tasks, n):
    t = torch.tensor(tasks)
    return torch.cat([F.one_hot(t[:, j], n) for j in range(t.shape[1])], 1).float(), t


# ---------------------------------------------------------------- agents
class Sender(nn.Module):
    """GRU Sender: the task embedding and its own previous symbol enter at every step."""

    def __init__(self, n_in, vocab, hidden, feedback=True):
        super().__init__()
        self.vocab, self.feedback = vocab, feedback
        self.embed = nn.Linear(n_in, hidden)
        self.cell = nn.GRUCell(hidden + vocab + 1, hidden)
        self.head = nn.Linear(hidden, vocab)

    def forward(self, task_onehot, steps, greedy=False):
        """Returns symbols (B, steps), log-prob sum (B,), entropy sum (B,); self.last_logprobs = per-step logits."""
        B = task_onehot.shape[0]
        e = torch.tanh(self.embed(task_onehot))
        h = e
        prev = torch.zeros(B, self.vocab + 1)
        prev[:, -1] = 1  # start token
        out, logp, ent, lps = [], torch.zeros(B), torch.zeros(B), []
        slp, shs = [], []  # per-step log-probs and policy states (discounted REINFORCE / A2C)
        for _ in range(steps):
            h = self.cell(torch.cat([e, prev], 1), h)
            dist = torch.distributions.Categorical(logits=self.head(h))
            s = dist.probs.argmax(1) if greedy else dist.sample()
            lp = dist.log_prob(s)
            logp, ent = logp + lp, ent + dist.entropy()
            slp.append(lp)
            shs.append(h)
            out.append(s)
            lps.append(dist.logits)
            if self.feedback:  # grut: prev stays the start token
                prev = F.one_hot(s, self.vocab + 1).float()
        self.step_logp, self.step_h = torch.stack(slp, 1), torch.stack(shs, 1)
        self.last_logprobs = torch.stack(lps, 1)  # (B, steps, V)
        return torch.stack(out, 1), logp, ent


class LinearSender(nn.Module):
    """Linear-state Sender: h_0 = W x, logits_t = U h_t + c, h_{t+1} = A h_t. The task enters once; no clock, no
    feedback of its own symbols. kind: linear (A free, init 0.95 x orthogonal), spec (spectral norm of A = 1),
    orth (A orthogonal)."""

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
        Aw = self.A.weight  # a parametrized weight is rebuilt on every access: once per forward
        out, logp, ent, lps = [], torch.zeros(B), torch.zeros(B), []
        slp, shs = [], []  # per-step log-probs and policy states (discounted REINFORCE / A2C)
        for _ in range(steps):
            dist = torch.distributions.Categorical(logits=self.head(h))
            s = dist.probs.argmax(1) if greedy else dist.sample()
            lp = dist.log_prob(s)
            logp, ent = logp + lp, ent + dist.entropy()
            slp.append(lp)
            shs.append(h)
            out.append(s)
            lps.append(dist.logits)
            h = F.linear(h, Aw)
        self.step_logp, self.step_h = torch.stack(slp, 1), torch.stack(shs, 1)
        self.last_logprobs = torch.stack(lps, 1)
        return torch.stack(out, 1), logp, ent


class InputOnceGRUSender(nn.Module):
    """Input-once GRU Sender: the input conditions of the linear Senders with the GRU's non-linear state update.
    h_0 = W x (linear, no bias), logits_t = U h_t + c (one read-out for every step), h_{t+1} = GRUCell(h_t) with no
    input: neither the task nor its own previous symbol enters after h_0. The GRUCell is given a constant zero input
    of width 1, so its input weights never act (and get zero gradient) and its input biases act as gate biases."""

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
        slp, shs = [], []  # per-step log-probs and policy states (discounted REINFORCE / A2C)
        for _ in range(steps):
            dist = torch.distributions.Categorical(logits=self.head(h))
            s = dist.probs.argmax(1) if greedy else dist.sample()
            lp = dist.log_prob(s)
            logp, ent = logp + lp, ent + dist.entropy()
            slp.append(lp)
            shs.append(h)
            out.append(s)
            lps.append(dist.logits)
            h = self.cell(zero, h)
        self.step_logp, self.step_h = torch.stack(slp, 1), torch.stack(shs, 1)
        self.last_logprobs = torch.stack(lps, 1)
        return torch.stack(out, 1), logp, ent


class LinearCell(nn.Module):
    """Receiver cell of --receiver_cell orth / linear / spec: h' = B h + V u (no bias, no non-linearity), B orthogonal /
    free (init 0.95 x orthogonal) / spectral norm 1, as the linear Senders' A. Same call as nn.GRUCell(u, h)."""

    def __init__(self, n_in, hidden, kind):
        super().__init__()
        self.V = nn.Linear(n_in, hidden, bias=False)
        self.B = nn.Linear(hidden, hidden, bias=False)
        nn.init.orthogonal_(self.B.weight)
        if kind == "orth":
            torch.nn.utils.parametrizations.orthogonal(self.B)
        elif kind == "spec":
            torch.nn.utils.parametrizations.spectral_norm(self.B)
        elif kind == "linear":
            with torch.no_grad():
                self.B.weight.mul_(0.95)
        else:
            raise ValueError(kind)

    def forward(self, u, h):
        return self.B(h) + self.V(u)


RECEIVER_CELLS = ("gru", "orth", "linear", "spec")


def make_cell(kind, n_in, hidden):
    return nn.GRUCell(n_in, hidden) if kind == "gru" else LinearCell(n_in, hidden, kind)


def make_sender(kind, n_in, vocab, hidden):
    if kind == "gru":
        return Sender(n_in, vocab, hidden)
    if kind == "grut":
        return Sender(n_in, vocab, hidden, feedback=False)
    if kind == "gru1":
        return InputOnceGRUSender(n_in, vocab, hidden)
    return LinearSender(n_in, vocab, hidden, kind)


class Receiver(nn.Module):
    """Every-step Receiver over K phases. Inputs per step: symbol (V + start), one (n + 2)-way 'done so far' input per
    non-final attribute, own previous action (n + none). One n-way head per phase."""

    def __init__(self, n, K, vocab, hidden, cell="gru"):
        super().__init__()
        self.n, self.K, self.vocab, self.hidden = n, K, vocab, hidden
        self.cell = make_cell(cell, vocab + 1 + (K - 1) * (n + 2) + n + 1, hidden)
        self.heads = nn.ModuleList([nn.Linear(hidden, n) for _ in range(K)])

    def forward(self, symbols, ends, greedy=False):
        """ends: last step of each phase. Returns (B, K) decoded values (-1 = a wrong walk step), log-prob sum, entropy
        sum."""
        B, n, T = symbols.shape[0], self.n, ends[-1]
        starts = [1] + [e + 1 for e in ends[:-1]]
        h = torch.zeros(B, self.hidden)
        held = [F.one_hot(torch.full((B,), n), n + 2).float() for _ in range(self.K - 1)]
        last = F.one_hot(torch.full((B,), n), n + 1).float()
        logp, ent = torch.zeros(B), torch.zeros(B)
        out = []
        walk_ok, val, j = torch.ones(B, dtype=torch.bool), torch.zeros(B, dtype=torch.long), 0
        slp, shs, lgs, acts = [], [], [], []  # one per action, at steps t = 1..T
        for t in range(T + 1):
            seen = self.observe(symbols, t)
            h = self.cell(torch.cat([seen] + held + [last], 1), h)
            if t == 0:
                continue
            while t > ends[j]:
                j += 1
            dist = torch.distributions.Categorical(logits=self.heads[j](h))
            a = dist.probs.argmax(1) if greedy else dist.sample()
            lp = dist.log_prob(a)
            logp, ent = logp + lp, ent + dist.entropy()
            slp.append(lp)
            shs.append(h)
            lgs.append(dist.logits)
            acts.append(a)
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
        self.step_logp, self.step_h, self.step_t = torch.stack(slp, 1), torch.stack(shs, 1), list(range(1, T + 1))
        self.step_a = torch.stack(acts, 1)  # (B, T) actions at steps 1..T (--intrinsic count)
        self.phase_logits = [lgs[e - 1] for e in ends]  # (B, n) log-probs of each attribute's decision
        return torch.stack(out, 1), logp, ent

    def observe(self, symbols, t):
        """Symbol input at step t: m_t (the symbol sent at step t - 1), the start token at step 0."""
        B = symbols.shape[0]
        return F.one_hot(symbols[:, t - 1] if t > 0 else torch.full((B,), self.vocab), self.vocab + 1).float()


class TupleStepReceiver(Receiver):
    """Every-step Receiver for a tuple message (--receiver step_tuple): the symbol input is K slots, each a (V + 1)-way
    one-hot; at step 1 they hold m_1, ..., m_K, at every other step (0, 2, ..., T) all K are "none" (index V). Walk
    steps, 'done so far' and previous-action inputs, heads and reward as the every-step Receiver."""

    def __init__(self, n, K, vocab, hidden, cell="gru"):
        nn.Module.__init__(self)
        self.n, self.K, self.vocab, self.hidden = n, K, vocab, hidden
        self.msg_len = K
        self.cell = make_cell(cell, K * (vocab + 1) + (K - 1) * (n + 2) + n + 1, hidden)
        self.heads = nn.ModuleList([nn.Linear(hidden, n) for _ in range(K)])

    def observe(self, symbols, t):
        B, K = symbols.shape[0], self.K
        if t == 1:
            return torch.cat([F.one_hot(symbols[:, j], self.vocab + 1).float() for j in range(K)], 1)
        return F.one_hot(torch.full((B, K), self.vocab), self.vocab + 1).float().reshape(B, -1)


class TupleWalkReceiver(TupleStepReceiver):
    """Both-tuple delayed Receiver (--receiver tuple_walk, 2026-11-23): input as TupleStepReceiver (the tuple m_1..m_K at
    step 1, "none" otherwise), steps 1..T = K d as the delayed game; the walk steps are those of the delayed game (phase
    j's first d - 1 steps, head j, right action 0), but the per-phase decision steps ends[j] < T carry no action, and at
    step T all K values are output at once (head j on the final state). Attribute j is right iff phase j's walks were
    all 0 and value j is right (as the delayed game). 'done so far' stays "none"; previous action = "none" after a step
    without action. Same parameters / initialisation as TupleStepReceiver."""

    def forward(self, symbols, ends, greedy=False):
        B, n, K, T = symbols.shape[0], self.n, self.K, ends[-1]
        starts = [1] + [e + 1 for e in ends[:-1]]
        h = torch.zeros(B, self.hidden)
        held = [F.one_hot(torch.full((B,), n), n + 2).float() for _ in range(K - 1)]
        none = F.one_hot(torch.full((B,), n), n + 1).float()
        last = none
        logp, ent = torch.zeros(B), torch.zeros(B)
        walk_ok = [torch.ones(B, dtype=torch.bool) for _ in range(K)]
        slp, shs, times = [], [], []
        for t in range(T + 1):
            h = self.cell(torch.cat([self.observe(symbols, t)] + held + [last], 1), h)
            if t == 0:
                continue
            j = next(i for i in range(K) if t <= ends[i])
            if t < ends[j]:  # walk step of phase j (t >= starts[j])
                dist = torch.distributions.Categorical(logits=self.heads[j](h))
                a = dist.probs.argmax(1) if greedy else dist.sample()
                lp = dist.log_prob(a)
                logp, ent = logp + lp, ent + dist.entropy()
                slp.append(lp); shs.append(h); times.append(t)
                walk_ok[j] = walk_ok[j] & (a == 0)
                last = F.one_hot(a, n + 1).float()
            elif t < T:  # phase j's decision step in the delayed game: no action here
                last = none
        out, lgs, lpT = [], [], torch.zeros(B)
        for j in range(K):  # the joint decision at step T
            dist = torch.distributions.Categorical(logits=self.heads[j](h))
            a = dist.probs.argmax(1) if greedy else dist.sample()
            lp = dist.log_prob(a)
            logp, ent, lpT = logp + lp, ent + dist.entropy(), lpT + lp
            out.append(torch.where(walk_ok[j], a, torch.full_like(a, -1)))
            lgs.append(dist.logits)
        slp.append(lpT); shs.append(h); times.append(T)
        self.step_logp, self.step_h, self.step_t = torch.stack(slp, 1), torch.stack(shs, 1), times
        self.phase_logits = lgs
        self.starts = starts
        return torch.stack(out, 1), logp, ent


class ZeroDelayReceiver(Receiver):
    """No-delay Receiver (d = 0): the every-step Receiver's GRU and heads (same parameters, same initialisation), run
    over the whole message (start token, m_1, ..., m_K; the 'done so far' and previous-action inputs stay "none"), then
    all K actions at once from the final state, one head per attribute."""

    def forward(self, symbols, ends, greedy=False):
        B, n, K = symbols.shape[0], self.n, self.K
        h = torch.zeros(B, self.hidden)
        held = [F.one_hot(torch.full((B,), n), n + 2).float() for _ in range(K - 1)]
        last = F.one_hot(torch.full((B,), n), n + 1).float()
        for t in range(symbols.shape[1] + 1):
            seen = F.one_hot(symbols[:, t - 1] if t > 0 else torch.full((B,), self.vocab), self.vocab + 1).float()
            h = self.cell(torch.cat([seen] + held + [last], 1), h)
        logp, ent, out, lgs = torch.zeros(B), torch.zeros(B), [], []
        for j in range(K):
            dist = torch.distributions.Categorical(logits=self.heads[j](h))
            a = dist.probs.argmax(1) if greedy else dist.sample()
            logp, ent = logp + dist.log_prob(a), ent + dist.entropy()
            out.append(a)
            lgs.append(dist.logits)
        self.phase_logits = lgs
        # the K actions are one decision at step K (after reading m_K)
        self.step_logp, self.step_h, self.step_t = logp[:, None], h[:, None], [symbols.shape[1]]
        return torch.stack(out, 1), logp, ent


# ---------------------------------------------------------------- novelty bonus of the Receiver (--intrinsic, 2026-12-02)
class EllipticalBonus:
    """Elliptical novelty bonus on the Receiver's recurrent state phi = z (detached): b = phi^T C^-1 phi.
    Global (--intrinsic ellip): C = lambda I + S, S = sum of phi phi^T over every state seen so far; the bonus of a batch
    uses C before the batch, then S <- decay * S + sum over the batch (all steps). lambda I is not decayed.
    Episodic (--intrinsic ellip_ep, as E3B): C restarts at lambda I in every episode; the state at step t is scored
    against the earlier states of its own episode (Sherman-Morrison updates, one C per episode)."""

    def __init__(self, dim, lam, decay, episodic):
        self.lam, self.decay, self.episodic = lam, decay, episodic
        self.S = torch.zeros(dim, dim, dtype=torch.float64)

    def __call__(self, phi):
        phi = phi.detach().double()  # (B, m, D)
        Bn, m, D = phi.shape
        eye = torch.eye(D, dtype=torch.float64)
        if self.episodic:
            Ci = (eye / self.lam).expand(Bn, D, D).clone()
            out = []
            for t in range(m):
                x = phi[:, t]
                Cx = (Ci @ x[:, :, None]).squeeze(-1)
                b = (x * Cx).sum(1)
                out.append(b)
                Ci = Ci - Cx[:, :, None] * Cx[:, None, :] / (1 + b)[:, None, None]
            return torch.stack(out, 1).float()
        Ci = torch.linalg.inv(self.lam * eye + self.S)
        b = torch.einsum("bmd,de,bme->bm", phi, Ci, phi)
        X = phi.reshape(-1, D)
        self.S = self.decay * self.S + X.T @ X
        return b.float()


class CountBonus:
    """Count bonus on the Receiver's history (--intrinsic count): the state at step t is keyed by its prefix (m_1, a_1,
    m_2, ..., a_{t-1}, m_t) (symbols read, own actions); b = 1 / sqrt(N + 1), N = visits before this batch; then the
    batch's visits are added. Novelty of whole combinations, the baseline of the elliptical bonus's novelty of parts."""

    def __init__(self, base, T):
        self.base, self.N = base, {}
        assert base ** (2 * T) < 2 ** 62, "prefix key would overflow int64"

    def __call__(self, syms, acts):
        Bn, T = acts.shape
        s, a = syms.numpy().astype(np.int64) + 1, acts.numpy().astype(np.int64) + 1  # digits 1..base-1: lengths differ
        key, keys = np.zeros(Bn, dtype=np.int64), []
        for t in range(T):
            key = key * self.base + s[:, t]
            keys.append(key.copy())
            key = key * self.base + a[:, t]
        keys = np.stack(keys, 1)
        uniq, inv, cnt = np.unique(keys, return_inverse=True, return_counts=True)
        prev = np.array([self.N.get(int(k), 0) for k in uniq])
        for k, c in zip(uniq.tolist(), cnt.tolist()):
            self.N[k] = self.N.get(k, 0) + c
        return torch.tensor((1.0 / np.sqrt(prev + 1.0))[inv.reshape(-1)].reshape(Bn, T), dtype=torch.float32)


def intrinsic_returns(b, beta):
    """Bonus b (B, T) of the states z_1..z_T -> intrinsic reward of the action at step t = beta * b(z_{t+1}) (the state
    its action leads to; none for the last action) and the undiscounted rewards-to-go of each action (B, T)."""
    r = torch.zeros_like(b)
    r[:, :-1] = beta * b[:, 1:]
    return r, r.flip(1).cumsum(1).flip(1)


class ValueHead(nn.Module):
    """A2C value function of one agent: a small MLP on the agent's own policy state h_t, DETACHED (the value loss
    trains only this head, so the policy network -- e.g. the orthogonal Sender's W, A, U -- gets exactly the actor
    gradient it gets under REINFORCE, with the advantage replaced)."""

    def __init__(self, hidden, width=64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(hidden, width), nn.Tanh(), nn.Linear(width, 1))

    def forward(self, h):
        return self.net(h.detach()).squeeze(-1)


def step_coefs(times, T, gamma):
    """gamma^(T - t) for actions at steps t (the one reward R arrives at step T, after the last action)."""
    return torch.tensor([gamma ** (T - t) for t in times])


def gae(values, times, R, T, gamma, lam):
    """GAE over one agent's actions at (possibly irregular) steps times[0] < ... (reward R at step T): delta_i =
    gamma^(t_{i+1} - t_i) V_{i+1} - V_i (last: gamma^(T - t_m) R - V_m), A_i = delta_i + (gamma lam)^(t_{i+1} - t_i)
    A_{i+1}. Returns advantages and value targets A + V (both detached), (B, m)."""
    V = values.detach()
    m = V.shape[1]
    adv = torch.zeros_like(V)
    nxt = torch.zeros_like(R)
    for i in reversed(range(m)):
        if i == m - 1:
            delta = gamma ** (T - times[i]) * R - V[:, i]
            nxt = delta
        else:
            g = times[i + 1] - times[i]
            delta = gamma ** g * V[:, i + 1] - V[:, i]
            nxt = delta + (gamma * lam) ** g * nxt
        adv[:, i] = nxt
    return adv, adv + V


# ---------------------------------------------------------------- play / evaluation
def play(sender, receiver, tasks, n, ends, greedy=False, r_greedy=None):
    x, t = onehot_tasks(tasks, n)
    syms, s_logp, s_ent = sender(x, getattr(receiver, "msg_len", None) or msg_steps(ends), greedy=greedy)
    with torch.nn.utils.parametrize.cached():  # a parametrized B (--receiver_cell orth / spec) is built once per call
        vals, r_logp, r_ent = receiver(syms, ends, greedy=greedy if r_greedy is None else r_greedy)
    return dict(ok=vals == t, s_logp=s_logp, s_ent=s_ent, r_logp=r_logp, r_ent=r_ent, t=t, syms=syms)


def stage_returns(times, ends, r, strict):
    """Per-phase rewards r (B, K), phase j's reward at step ends[j] (--reward stage). Return of an action at step t =
    the sum of the rewards it can still affect: phases with ends[j] >= t (Receiver actions, strict=False) or
    ends[j] > t (Sender symbols, sent at t and read at t + 1, strict=True). -> (B, len(times)), undiscounted."""
    m = torch.tensor([[float(e > t if strict else e >= t) for t in times] for e in ends])  # (K, steps)
    return r @ m


def evaluate(sender, receiver, tasks, n, ends, samples=200):
    """Greedy accuracy (all attributes right = "both", and per attribute), then all-right with sampled actions."""
    if not tasks:  # --holdout none: no held-out task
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


def topsim(sender, n, K, steps):
    """Spearman correlation between the Hamming distance of the greedy messages and the number of differing attributes,
    over all pairs of the n^K tasks."""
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


def positional_probe(sender, train, test, n, K, steps, vocab, samples=200, alpha=0.5):
    """Per attribute, naive Bayes over (position, symbol) fit on sampled messages of SEEN tasks, applied to unseen."""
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


def interaction_share(sender, train, n, steps):
    """Non-additivity of the Sender on SEEN tasks: along the greedy message, the per-position logits centred over
    symbols are fit by sum_j a_j[x_j] + c (least squares); residual SS / total SS (0 = additive in the attributes)."""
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


# ---------------------------------------------------------------- training
def reinit(module):  # as in tankyu2026/tankyu/toy/signaling.py
    for m in module.modules():
        if hasattr(m, "reset_parameters") and m is not module:
            m.reset_parameters()


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--n_attr", type=int, default=2, help="number of attributes K")
    p.add_argument("--n", type=int, default=5, help="values per attribute (= Receiver actions per step)")
    p.add_argument("--vocab", type=int, default=None, help="Sender symbols (default n)")
    p.add_argument("--delay", type=int, default=1, help="d: phase j ends at step j * d; 0 = the no-delay game")
    p.add_argument("--holdout", choices=["diag", "sum", "sum_subset", "fixed_n", "fixed_n_mp", "none"], default=None,
                   help="default: diag for K = 2, none for K = 1, sum else")
    p.add_argument("--n_train", type=int, default=18, help="--holdout sum_subset / fixed_n / fixed_n_mp: training tasks")
    p.add_argument("--sender", choices=SENDERS, default="gru")
    p.add_argument("--receiver", choices=["auto", "joint", "step_tuple", "tuple_walk"], default="auto",
                   help="auto: the no-delay Receiver at d = 0, every-step otherwise; joint: one joint decision after "
                        "the whole K d-symbol message; step_tuple: K-symbol tuple message seen at step 1, every-step "
                        "Receiver (mixed games, d >= 1)")
    p.add_argument("--receiver_cell", choices=RECEIVER_CELLS, default="gru",
                   help="gru: the GRU Receiver (default); orth: orthogonal linear Receiver z_t = B z_{t-1} + V u_t "
                        "(B orthogonal); linear / spec: B free / spectral norm 1 (2026-11-30)")
    p.add_argument("--updates", type=int, default=10000)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--hidden", type=int, default=64)
    p.add_argument("--optimizer", choices=list(OPTIMIZERS), default="adam")
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--entropy", type=float, default=0.01)
    # reward content and Receiver training (2026-11-22, report_1122). all = 1 iff every attribute right (the original);
    # partial = fraction of attributes right, at the last step; stage = attribute j's 1/K at the step of its decision
    # (every action / symbol learns from the rewards after it, undiscounted, baseline = batch mean per step; d >= 1).
    # --receiver_loss ce: the Receiver decides greedily and is trained by per-attribute cross-entropy (no sampling);
    # the Sender (REINFORCE) gets reward = -(sum of the Receiver's per-attribute cross-entropy). d = 0 or d = 1.
    p.add_argument("--reward", choices=["all", "partial", "stage"], default="all")
    p.add_argument("--receiver_loss", choices=["reinforce", "ce"], default="reinforce")
    p.add_argument("--algo", choices=["reinforce", "a2c"], default="reinforce",
                   help="reinforce: --gamma 1 = the original (undiscounted, batch-mean baseline); a2c: value heads + GAE")
    p.add_argument("--gamma", type=float, default=1.0, help="discount per step (reward at the last step T)")
    p.add_argument("--gae_lambda", type=float, default=0.95)
    p.add_argument("--value_coef", type=float, default=0.5)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--eval_every", type=int, default=500)
    p.add_argument("--out", required=True)
    p.add_argument("--save_models", action="store_true", help="also write <out>.pt (state dicts)")
    # Receiver reset, ported from tankyu2026/tankyu/toy/signaling.py (2026-11-21): every R updates, reinitialise every
    # submodule of the Receiver (reset_parameters) and rebuild its optimizer; at most --receiver_reset_max times and
    # never in the last full interval (10,000 updates, R = 2500 -> resets at 2500 / 5000 / 7500). Sender untouched.
    p.add_argument("--receiver_reset_every", type=int, default=0)
    p.add_argument("--receiver_reset_max", type=int, default=6)
    p.add_argument("--save_every", type=int, default=0,
                   help="with --save_models: also keep the state dicts every N updates in <out>.pt ('checkpoints'); "
                        "no random draws, so the run is unchanged")
    # novelty bonus of the Receiver (2026-12-02): reward of the Receiver's action at step t += beta * b(z_{t+1}); the
    # Sender's reward is unchanged. none = the code path above, unchanged.
    p.add_argument("--intrinsic", choices=["none", "ellip", "ellip_ep", "count"], default="none",
                   help="ellip: phi^T C^-1 phi on the Receiver cell's state (C over all states so far); ellip_ep: C per "
                        "episode (E3B); count: 1/sqrt(N) of the (symbols, own actions) prefix")
    p.add_argument("--int_beta", type=float, default=0.0, help="beta: scale of the intrinsic reward")
    p.add_argument("--int_lambda", type=float, default=0.1, help="lambda of C = lambda I + sum phi phi^T")
    p.add_argument("--int_decay", type=float, default=1.0, help="gamma_C: S <- gamma_C S + batch sum (1 = no decay)")
    args = p.parse_args(argv)
    K, n = args.n_attr, args.n
    V = args.vocab or n
    holdout = args.holdout or {1: "none", 2: "diag"}.get(K, "sum")
    ends = [(j + 1) * args.delay for j in range(K)]  # d = 0: [0] * K
    T = msg_steps(ends)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)
    if holdout == "sum_subset":  # own RNG: the training streams are untouched
        train, test = sum_subset_split(n, K, args.n_train, np.random.default_rng([args.seed, 20261113]))
    elif holdout in ("fixed_n", "fixed_n_mp"):  # own RNG, independent of Sender and d: same split per seed
        split_info = {}
        train, test = fixed_n_split(n, K, args.n_train, np.random.default_rng([args.seed, n, K, args.n_train, 20261117]),
                                    min_pair=holdout == "fixed_n_mp", info=split_info)
    else:
        train, test = task_split(n, K, holdout)
    sender = make_sender(args.sender, K * n, V, args.hidden)
    if args.reward == "stage" and (args.delay < 1 or args.receiver != "auto" or args.algo != "reinforce"):
        p.error("--reward stage needs --delay >= 1, the every-step Receiver and REINFORCE")
    if args.receiver_loss == "ce" and (args.delay > 1 or args.receiver != "auto" or args.algo != "reinforce"
                                       or args.reward != "all"):
        p.error("--receiver_loss ce: d = 0 or 1, --receiver auto, REINFORCE, --reward all")
    if (args.reward != "all" or args.receiver_loss == "ce") and (args.algo != "reinforce" or args.gamma != 1.0):
        p.error("--reward partial / stage, --receiver_loss ce: undiscounted REINFORCE only")
    if args.receiver != "auto" and args.delay < 1:
        p.error("--receiver joint / step_tuple / tuple_walk need --delay >= 1")
    if args.intrinsic != "none" and (args.delay < 1 or args.receiver != "auto" or args.algo != "reinforce"
                                     or args.gamma != 1.0 or args.reward not in ("all", "partial")
                                     or args.receiver_loss != "reinforce"):
        p.error("--intrinsic: every-step Receiver (--receiver auto, --delay >= 1), undiscounted REINFORCE, --reward all "
                "or partial")
    rclass = {"auto": ZeroDelayReceiver if args.delay == 0 else Receiver, "joint": ZeroDelayReceiver,
              "step_tuple": TupleStepReceiver, "tuple_walk": TupleWalkReceiver}[args.receiver]
    receiver = rclass(n, K, V, args.hidden) if args.receiver_cell == "gru" else \
        rclass(n, K, V, args.hidden, cell=args.receiver_cell)
    L = getattr(receiver, "msg_len", None) or T  # message length (K for step_tuple)
    if args.algo == "a2c":  # created after the agents: their initialisation is unchanged
        sender.value, receiver.value = ValueHead(args.hidden), ValueHead(args.hidden)
    s_times = list(range(T)) if L == T else [0] * L  # the Sender emits m at steps 0..T-1 (tuple: all at 0); reward at T
    opt = {id(m): OPTIMIZERS[args.optimizer](m.parameters(), args.lr) for m in (sender, receiver)}
    curve, train_successes, checkpoints = [], [], {}
    if args.intrinsic in ("ellip", "ellip_ep"):
        bonus = EllipticalBonus(args.hidden, args.int_lambda, args.int_decay, args.intrinsic == "ellip_ep")
    elif args.intrinsic == "count":
        bonus = CountBonus(max(V, n) + 1, T)
    int_log, int_acc = [], None  # per eval_every window: mean extrinsic / intrinsic return, bonus per step position
    resets = 0
    t0 = time.time()
    for step in range(1, args.updates + 1):
        tasks = [train[k] for k in rng.integers(len(train), size=args.batch)]
        o = play(sender, receiver, tasks, n, ends, r_greedy=True if args.receiver_loss == "ce" else None)
        R = o["ok"].all(1).float()
        train_successes.append(int(R.sum()))
        if args.intrinsic != "none":  # no random draws: the agents' streams are those of the run without it
            b = bonus(receiver.step_h) if args.intrinsic != "count" else bonus(o["syms"], receiver.step_a)
            Rx = R if args.reward == "all" else o["ok"].float().mean(1)
            r_int, G_int = intrinsic_returns(b, args.int_beta)
            G = Rx[:, None] + G_int  # Receiver's return of each action
            adv = Rx - Rx.mean()
            losses = {id(sender): -(adv * o["s_logp"]).mean() - args.entropy * o["s_ent"].mean(),
                      id(receiver): -((G - G.mean(0)) * receiver.step_logp).sum(1).mean()
                      - args.entropy * o["r_ent"].mean()}
            acc = torch.stack([Rx.mean(), r_int.sum(1).mean()]).tolist() + b.mean(0).tolist() + [1]
            int_acc = acc if int_acc is None else [x + y for x, y in zip(int_acc, acc)]
        elif args.receiver_loss == "ce":
            ce = sum(-lg.gather(1, o["t"][:, j:j + 1]).squeeze(1) for j, lg in enumerate(receiver.phase_logits))
            Rs = -ce.detach()
            adv = Rs - Rs.mean()
            losses = {id(sender): -(adv * o["s_logp"]).mean() - args.entropy * o["s_ent"].mean(),
                      id(receiver): ce.mean()}
        elif args.reward == "partial":
            Rp = o["ok"].float().mean(1)
            adv = Rp - Rp.mean()
            losses = {id(sender): -(adv * o["s_logp"]).mean() - args.entropy * o["s_ent"].mean(),
                      id(receiver): -(adv * o["r_logp"]).mean() - args.entropy * o["r_ent"].mean()}
        elif args.reward == "stage":
            rj = o["ok"].float() / K
            losses = {}
            for m, times, ent, strict in ((sender, s_times, o["s_ent"], True), (receiver, receiver.step_t, o["r_ent"], False)):
                G = stage_returns(times, ends, rj, strict)
                losses[id(m)] = -((G - G.mean(0)) * m.step_logp).sum(1).mean() - args.entropy * ent.mean()
        elif args.algo == "reinforce" and args.gamma == 1.0:  # the original update (bit-identical)
            adv = R - R.mean()
            losses = {id(sender): -(adv * o["s_logp"]).mean() - args.entropy * o["s_ent"].mean(),
                      id(receiver): -(adv * o["r_logp"]).mean() - args.entropy * o["r_ent"].mean()}
        elif args.algo == "reinforce":  # G_t = gamma^(T-t) R; baseline = its batch mean = gamma^(T-t) mean(R)
            adv = R - R.mean()
            losses = {}
            for m, times, ent in ((sender, s_times, o["s_ent"]), (receiver, receiver.step_t, o["r_ent"])):
                c = step_coefs(times, T, args.gamma)
                losses[id(m)] = -((adv[:, None] * c[None]) * m.step_logp).sum(1).mean() - args.entropy * ent.mean()
        else:  # A2C: advantages from GAE on each agent's own value head; value loss value_coef * MSE
            losses = {}
            for m, times, ent in ((sender, s_times, o["s_ent"]), (receiver, receiver.step_t, o["r_ent"])):
                v = m.value(m.step_h)
                a, ret = gae(v, times, R, T, args.gamma, args.gae_lambda)
                losses[id(m)] = (-(a * m.step_logp).sum(1).mean() + args.value_coef * ((v - ret) ** 2).mean()
                                 - args.entropy * ent.mean())
        for m in (sender, receiver):
            opt[id(m)].zero_grad()
            losses[id(m)].backward()
            opt[id(m)].step()
        if args.save_every and step % args.save_every == 0:
            checkpoints[step] = {m: {k: v.detach().clone() for k, v in net.state_dict().items()}
                                 for m, net in (("sender", sender), ("receiver", receiver))}
        if args.receiver_reset_every and step % args.receiver_reset_every == 0 and resets < args.receiver_reset_max \
                and step <= args.updates - args.receiver_reset_every:  # same order as the original: after the update
            reinit(receiver)
            opt[id(receiver)] = OPTIMIZERS[args.optimizer](receiver.parameters(), args.lr)
            resets += 1
        if int_acc is not None and (step % args.eval_every == 0 or step == args.updates):
            c = int_acc[-1]
            int_log.append({"update": step, "ext": int_acc[0] / c, "int": int_acc[1] / c,
                            "bonus_by_step": [x / c for x in int_acc[2:-1]]})
            int_acc = None
        if step % args.eval_every == 0 or step == args.updates:
            curve.append({"update": step, "seen": evaluate(sender, receiver, train, n, ends, samples=20)["both"],
                          "unseen": evaluate(sender, receiver, test, n, ends, samples=20)["both"] if test else None})

    ts, messages = topsim(sender, n, K, L)
    result = {"args": vars(args), "holdout": holdout, "ends": ends, "train_tasks": train, "test_tasks": test,
              "seen": evaluate(sender, receiver, train, n, ends), "unseen": evaluate(sender, receiver, test, n, ends),
              "topsim": ts, "messages": messages,
              "probe": positional_probe(sender, train, test, n, K, L, V),
              "interaction_share": interaction_share(sender, train, n, L),
              "curve": curve, "train_successes": train_successes, "receiver_resets": resets, "seconds": time.time() - t0}
    if args.intrinsic != "none":
        result["intrinsic_log"] = int_log
    if holdout == "sum_subset":  # after everything else: the random draws above are unchanged
        rest = [t for t in itertools.product(range(n), repeat=K) if t not in set(train) | set(test)]
        result["unseen_all"] = evaluate(sender, receiver, rest, n, ends, samples=20)
        result["n_unseen_all"] = len(rest)
    if holdout in ("fixed_n", "fixed_n_mp"):  # split diagnostics (no random draws)
        result["split_info"] = split_info
        result["coverage"] = len(train) / n ** K
        result["value_counts"] = [np.bincount([t[j] for t in train], minlength=n).tolist() for j in range(K)]
        # attributes that are a function of the others on the training tasks (no two training tasks differ only in it)
        result["functional_attrs"] = no_pair_attrs(train)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    if args.save_models:
        ck = {"sender": sender.state_dict(), "receiver": receiver.state_dict(), "args": vars(args)}
        if checkpoints:
            ck["checkpoints"] = checkpoints
        torch.save(ck, args.out[:-5] + ".pt")
    with open(args.out, "w") as f:
        json.dump(result, f, indent=1)
    un = f"{result['unseen']['both']:.2f}" if test else "-"
    print(f"{args.out}: seen={result['seen']['both']:.2f} unseen={un} topsim={ts:.2f} "
          f"interaction={result['interaction_share']:.3f} successes={sum(train_successes)} ({result['seconds']:.0f}s)")


if __name__ == "__main__":
    main()
