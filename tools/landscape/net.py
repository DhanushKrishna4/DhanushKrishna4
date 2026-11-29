"""A small network, trained, and the loss over a plane through its weights.

Everything here is NumPy so the nightly job needs nothing heavier:

  data       512 points in [-1, 1]^2 labelled as a 4 x 4 checkerboard
  network    a tanh MLP, 16 hidden layers of 32 units, no skip connections
  training   full-batch Adam, 3000 steps, cross-entropy
  plane      theta* + alpha u + beta v, with u and v random directions scaled
             filter by filter (row by row of each weight matrix) to the norms
             of the trained weights they move, biases left alone
             (Li et al., "Visualizing the Loss Landscape of Neural Nets")
  grid       the training loss at every (alpha, beta) of a grid, each point
             a network of its own evaluated on all 512 points
"""

import math
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

DEPTH, WIDTH, POINTS = 16, 32, 512


def checkerboard(seed, n=POINTS):
    rng = np.random.default_rng(seed)
    x = rng.uniform(-1, 1, (n, 2))
    y = ((np.floor((x[:, 0] + 1) * 2) + np.floor((x[:, 1] + 1) * 2)) % 2).astype(np.int64)
    return x, y


def init(seed, depth=DEPTH, width=WIDTH):
    """Weights as [W1, b1, W2, b2, ...], W as (out, in); variance 1 / fan-in."""
    rng = np.random.default_rng(seed)
    sizes = [2] + [width] * depth + [2]
    ps = []
    for i in range(len(sizes) - 1):
        bound = 1.0 / math.sqrt(sizes[i])
        ps.append(rng.uniform(-1, 1, (sizes[i + 1], sizes[i])) * bound * math.sqrt(3))
        ps.append(rng.uniform(-1, 1, sizes[i + 1]) * bound)
    return ps


def count(ps):
    return int(sum(p.size for p in ps))


def loss_and_grads(ps, x, y):
    """Mean cross-entropy and its gradient, by hand."""
    hs = [x]
    h = x
    for i in range(0, len(ps) - 2, 2):
        h = np.tanh(h @ ps[i].T + ps[i + 1])
        hs.append(h)
    logits = h @ ps[-2].T + ps[-1]
    z = logits - logits.max(1, keepdims=True)
    p = np.exp(z)
    p /= p.sum(1, keepdims=True)
    n = len(y)
    loss = float(-np.log(p[np.arange(n), y] + 1e-300).mean())
    acc = float((logits.argmax(1) == y).mean())
    d = p
    d[np.arange(n), y] -= 1
    d /= n
    grads = [None] * len(ps)
    grads[-2] = d.T @ hs[-1]
    grads[-1] = d.sum(0)
    dh = d @ ps[-2]
    for k in range(len(ps) // 2 - 2, -1, -1):
        dz = dh * (1 - hs[k + 1] ** 2)
        grads[2 * k] = dz.T @ hs[k]
        grads[2 * k + 1] = dz.sum(0)
        dh = dz @ ps[2 * k]
    return loss, acc, grads


def train(ps, x, y, steps=3000, lr=3e-3):
    ps = [p.copy() for p in ps]
    m = [np.zeros_like(p) for p in ps]
    v = [np.zeros_like(p) for p in ps]
    b1, b2, eps = 0.9, 0.999, 1e-8
    for t in range(1, steps + 1):
        _, _, g = loss_and_grads(ps, x, y)
        for i in range(len(ps)):
            m[i] = b1 * m[i] + (1 - b1) * g[i]
            v[i] = b2 * v[i] + (1 - b2) * g[i] ** 2
            ps[i] -= lr * (m[i] / (1 - b1**t)) / (np.sqrt(v[i] / (1 - b2**t)) + eps)
    loss, acc, _ = loss_and_grads(ps, x, y)
    return ps, loss, acc


def direction(ps, seed):
    """A random direction scaled row by row to the weights' own norms; biases 0."""
    rng = np.random.default_rng(seed)
    d = []
    for i, p in enumerate(ps):
        if i % 2 == 0:
            r = rng.standard_normal(p.shape)
            r *= np.linalg.norm(p, axis=1, keepdims=True) / (np.linalg.norm(r, axis=1, keepdims=True) + 1e-10)
            d.append(r)
        else:
            d.append(np.zeros_like(p))
    return d


# ----------------------------------------------------------------------------
# The grid: one network per point. Worker processes each take rows of it.
_W = {}


def _setup(ps, u, v, x, y):
    _W.update(ps=[p.astype(np.float32) for p in ps], u=[p.astype(np.float32) for p in u],
              v=[p.astype(np.float32) for p in v], x=x.astype(np.float32), y=y)


def _losses(ab):
    a, b = ab[:, 0].astype(np.float32), ab[:, 1].astype(np.float32)
    ps, u, v, x, y = _W["ps"], _W["u"], _W["v"], _W["x"], _W["y"]
    out = np.empty(len(a), np.float32)
    for s in range(0, len(a), 256):
        aa, bb = a[s:s + 256, None, None], b[s:s + 256, None, None]
        h = np.broadcast_to(x, (len(aa),) + x.shape)
        for i in range(0, len(ps), 2):
            W = ps[i][None] + aa * u[i][None] + bb * v[i][None]
            z = np.matmul(h, W.transpose(0, 2, 1)) + ps[i + 1]
            h = np.tanh(z) if i < len(ps) - 2 else z
        z = h - h.max(-1, keepdims=True)
        lse = np.log(np.exp(z).sum(-1))
        picked = np.take_along_axis(z, y[None, :, None].repeat(len(aa), 0), -1)[..., 0]
        out[s:s + 256] = (lse - picked).mean(-1)
    return out


def grid(ps, u, v, x, y, alphas, betas, workers=None):
    """Loss at every (alpha, beta); rows are betas, columns alphas."""
    A, B = np.meshgrid(alphas, betas)
    ab = np.stack([A.ravel(), B.ravel()], 1)
    workers = workers or os.cpu_count() or 1
    chunks = np.array_split(ab, max(1, workers * 8))
    with ProcessPoolExecutor(workers, initializer=_setup, initargs=(ps, u, v, x, y)) as pool:
        parts = list(pool.map(_losses, chunks))
    L = np.concatenate(parts).reshape(len(betas), len(alphas))
    return np.nan_to_num(L, nan=1e4, posinf=1e4).clip(max=1e4)
