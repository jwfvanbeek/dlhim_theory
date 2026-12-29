"""Small MLP with manual backpropagation, and Adam.  Used by exp13-exp15."""
import numpy as np

ACT = {"tanh": (np.tanh, lambda z: 1 - np.tanh(z) ** 2),
       "relu": (lambda z: np.maximum(z, 0), lambda z: (z > 0).astype(float))}


def mlp_init(sizes, rng):
    par = []
    for fi, fo in zip(sizes[:-1], sizes[1:]):
        b = 1 / np.sqrt(fi)
        par += [rng.uniform(-b, b, (fi, fo)), rng.uniform(-b, b, fo)]
    return par


def mlp_fwd(par, X, act="tanh"):
    f = ACT[act][0]
    H, cache, L = X, [], len(par) // 2
    for l in range(L):
        Z = H @ par[2 * l] + par[2 * l + 1]
        cache.append((H, Z))
        H = f(Z) if l < L - 1 else Z
    return H, cache


def mlp_bwd(par, cache, dY, act="tanh"):
    df = ACT[act][1]
    grads, L, d = [None] * len(par), len(par) // 2, dY
    for l in reversed(range(L)):
        H, Z = cache[l]
        if l < L - 1:
            d = d * df(Z)
        grads[2 * l] = H.T @ d
        grads[2 * l + 1] = d.sum(0)
        d = d @ par[2 * l].T
    return grads


class Adam:
    def __init__(self, params, lr=1e-3):
        self.m = [np.zeros_like(q) for q in params]; self.v = [np.zeros_like(q) for q in params]
        self.t, self.lr = 0, lr

    def step(self, params, grads, b1=0.9, b2=0.999, e=1e-8):
        self.t += 1
        out = []
        for i, (q, g) in enumerate(zip(params, grads)):
            self.m[i] = b1 * self.m[i] + (1 - b1) * g
            self.v[i] = b2 * self.v[i] + (1 - b2) * g * g
            out.append(q - self.lr * (self.m[i] / (1 - b1**self.t)) / (np.sqrt(self.v[i] / (1 - b2**self.t)) + e))
        return out
