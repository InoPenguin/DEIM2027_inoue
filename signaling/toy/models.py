import torch
import torch.nn as nn
import torch.nn.functional as F

SENDERS = ("gru", "linear", "spec", "orth", "gru1")


# GRU Sender（課題の埋め込みと前の記号を毎ステップ入力）
class Sender(nn.Module):

    def __init__(self, n_in, vocab, hidden):
        super().__init__()
        self.vocab = vocab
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
            prev = F.one_hot(s, self.vocab + 1).float()
        self.last_logprobs = torch.stack(lps, 1)
        return torch.stack(out, 1), logp, ent


# 線形 Sender（linear：制約なし，spec：非拡大，orth：直交）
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
    if kind == "gru1":
        return InputOnceGRUSender(n_in, vocab, hidden)
    return LinearSender(n_in, vocab, hidden, kind)


# Receiver（GRU に観測を入れ，属性 j の出力層で行動を選ぶ）
class Receiver(nn.Module):

    def __init__(self, n, K, vocab, hidden):
        super().__init__()
        self.n, self.K, self.vocab, self.hidden = n, K, vocab, hidden
        self.cell = nn.GRUCell(vocab + 1 + (K - 1) * (n + 2) + n + 1, hidden)
        self.heads = nn.ModuleList([nn.Linear(hidden, n) for _ in range(K)])

    def update(self, h, obs):
        return self.cell(obs, h)

    def act(self, h, j, greedy=False):
        dist = torch.distributions.Categorical(logits=self.heads[j](h))
        a = dist.probs.argmax(1) if greedy else dist.sample()
        return a, dist.log_prob(a), dist.entropy()


# パラメータを初期化し直す（Receiver reset）
def reinit(module):
    for m in module.modules():
        if hasattr(m, "reset_parameters") and m is not module:
            m.reset_parameters()
