import torch
import torch.nn as nn
import torch.nn.functional as F

SENDERS = ("gru", "linear", "spec", "orth", "gru1", "grut")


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


# パラメータを初期化し直す（Receiver reset）
def reinit(module):
    for m in module.modules():
        if hasattr(m, "reset_parameters") and m is not module:
            m.reset_parameters()
