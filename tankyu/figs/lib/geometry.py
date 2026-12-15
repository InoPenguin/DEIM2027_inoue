import math

import numpy as np
import torch

RANDOM_COS = math.gamma(32) / (math.sqrt(math.pi) * math.gamma(32.5))


# RQ3 幾何：属性の違いを表すベクトルの角度と大きさ（ステップごと）
def geometry(snd, n, steps):
    with torch.no_grad():
        W = snd.embed.weight.numpy().astype(np.float64)
        A = snd.A.weight.numpy().astype(np.float64)
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    D1 = np.stack([W[:, i] - W[:, j] for i, j in pairs], 1)
    D2 = np.stack([W[:, n + i] - W[:, n + j] for i, j in pairs], 1)
    cos, n1, n2 = [], [], []
    for _ in range(steps):
        a, b = np.linalg.norm(D1, axis=0), np.linalg.norm(D2, axis=0)
        cos.append(float(np.abs((D1 / a).T @ (D2 / b)).mean()))
        n1.append(float(a.mean()))
        n2.append(float(b.mean()))
        D1, D2 = A @ D1, A @ D2
    return dict(cos=cos, norm_ing=n1, norm_goal=n2)
