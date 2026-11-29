"""Gradient descent over a computed loss grid, from everywhere at once.

From points spread over the whole plane (`seeds` per grid cell, jittered),
step down the log loss in short steps of even length until a step no longer
goes down (the minimum, or a pit of the slice), and count how many paths cross
each pixel. Where descents merge the count climbs, so the valleys gradient
descent drains through glow and the ridges between them stay dark.

A few of the paths are also kept whole, for the header's moving light.
"""

import numpy as np


def bilinear(a, x, y):
    h, w = a.shape
    x0 = np.clip(np.floor(x).astype(np.int64), 0, w - 2)
    y0 = np.clip(np.floor(y).astype(np.int64), 0, h - 2)
    fx, fy = x - x0, y - y0
    i = y0 * w + x0
    f = a.ravel()
    return (f[i] * (1 - fx) * (1 - fy) + f[i + 1] * fx * (1 - fy)
            + f[i + w] * (1 - fx) * fy + f[i + w + 1] * fx * fy)


def splat(dens, x, y):
    """Adds each point to the 2 x 2 pixels around it, bilinearly."""
    h, w = dens.shape
    px, py = x - 0.5, y - 0.5
    x0, y0 = np.floor(px).astype(np.int64), np.floor(py).astype(np.int64)
    ok = (x0 >= 0) & (y0 >= 0) & (x0 < w - 1) & (y0 < h - 1)
    x0, y0, px, py = x0[ok], y0[ok], px[ok], py[ok]
    fx, fy = px - x0, py - y0
    i = y0 * w + x0
    n = h * w
    acc = np.bincount(i, (1 - fx) * (1 - fy), n)
    acc += np.bincount(i + 1, fx * (1 - fy), n)
    acc += np.bincount(i + w, (1 - fx) * fy, n)
    acc += np.bincount(i + w + 1, fx * fy, n)
    dens += acc.reshape(h, w)


def descend(L, eps=1e-3, seeds=8, scale=2, step=0.3, max_steps=1500, keep=0, rng=None):
    """Returns (counts at `scale` x the grid, descents, kept paths in grid units)."""
    rng = rng or np.random.default_rng(0)
    H, W = L.shape
    F = np.log(L.astype(np.float64) + eps)
    gy, gx = np.gradient(F)
    n = H * W * seeds
    ys, xs = np.divmod(np.arange(n) // seeds, W)
    x = xs + rng.random(n)
    y = ys + rng.random(n)
    f = bilinear(F, x, y)
    dens = np.zeros((H * scale, W * scale))
    kept = rng.choice(n, keep, replace=False) if keep else np.zeros(0, np.int64)
    is_kept = np.zeros(n, bool)
    is_kept[kept] = True
    trail = {int(k): [(x[k], y[k])] for k in kept}
    alive = np.arange(n)
    bx, by, held = [], [], 0
    for _ in range(max_steps):
        if held > 2e7 or (alive.size == 0 and held):
            splat(dens, np.concatenate(bx), np.concatenate(by))
            bx, by, held = [], [], 0
        if alive.size == 0:
            break
        xa, ya = x[alive], y[alive]
        ga, gb = bilinear(gx, xa, ya), bilinear(gy, xa, ya)
        g = np.hypot(ga, gb) + 1e-12
        nx, ny = xa - step * ga / g, ya - step * gb / g
        inside = (nx >= 0) & (ny >= 0) & (nx <= W - 1) & (ny <= H - 1)
        nf = np.where(inside, bilinear(F, np.clip(nx, 0, W - 1), np.clip(ny, 0, H - 1)), np.inf)
        down = inside & (nf < f[alive] - 1e-9)
        keep_ = alive[down]
        x[keep_], y[keep_], f[keep_] = nx[down], ny[down], nf[down]
        bx.append(x[keep_] * scale)
        by.append(y[keep_] * scale)
        held += keep_.size
        if kept.size:
            for k in keep_[is_kept[keep_]]:
                trail[int(k)].append((x[k], y[k]))
        alive = keep_
    if held:
        splat(dens, np.concatenate(bx), np.concatenate(by))
    paths = [np.array(trail[int(k)]) for k in kept]
    return dens, n, paths


# Colour: pitch black to a rich, strong red, warm white only where the paths
# pile up (the LinkedIn banner's ramp).
RAMP = ([0, 0.3, 0.6, 0.85, 0.95, 1.0],
        [[45, 0, 5], [125, 0, 12], [205, 0, 20], [255, 22, 30], [255, 70, 60], [255, 190, 170]])


def tone(dens, q=0.995, lift=0.35):
    """Log tone map against a high percentile, then RAMP. Returns float RGB
    (0..1) and coverage (0..1)."""
    ref = np.quantile(dens[dens > 0], q)
    t = np.clip(np.log1p(dens) / np.log1p(ref), 0, 1)
    t = np.clip((t - lift) / (1 - lift), 0, 1)
    stops, cols = np.array(RAMP[0], float), np.array(RAMP[1], float) / 255
    rgb = np.stack([np.interp(t, stops, cols[:, c]) for c in range(3)], -1)
    return rgb, np.clip(t * 1.25, 0, 1)


def trace(L, starts, eps=1e-3, step=0.3, max_steps=1200):
    """Whole descent paths (grid units) from the given starts, run together."""
    H, W = L.shape
    F = np.log(L.astype(np.float64) + eps)
    gy, gx = np.gradient(F)
    x, y = starts[:, 0].astype(np.float64).copy(), starts[:, 1].astype(np.float64).copy()
    f = bilinear(F, x, y)
    K = len(x)
    pos = np.full((max_steps + 1, K, 2), np.nan, np.float32)
    pos[0, :, 0], pos[0, :, 1] = x, y
    length = np.zeros(K, np.int64)
    alive = np.arange(K)
    for s in range(max_steps):
        if alive.size == 0:
            break
        xa, ya = x[alive], y[alive]
        ga, gb = bilinear(gx, xa, ya), bilinear(gy, xa, ya)
        g = np.hypot(ga, gb) + 1e-12
        nx, ny = xa - step * ga / g, ya - step * gb / g
        inside = (nx >= 0) & (ny >= 0) & (nx <= W - 1) & (ny <= H - 1)
        nf = np.where(inside, bilinear(F, np.clip(nx, 0, W - 1), np.clip(ny, 0, H - 1)), np.inf)
        down = inside & (nf < f[alive] - 1e-9)
        go = alive[down]
        x[go], y[go], f[go] = nx[down], ny[down], nf[down]
        pos[s + 1, go, 0], pos[s + 1, go, 1] = x[go], y[go]
        length[go] = s + 1
        alive = go
    return [pos[: length[k] + 1, k].astype(np.float64) for k in range(K)]
