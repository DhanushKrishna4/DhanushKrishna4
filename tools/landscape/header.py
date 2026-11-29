"""Tonight's header: a network trained tonight, its loss landscape, and five
million gradient descents across it, drawn behind the name.

  python tools/landscape/header.py [--date 2026-11-30] [--out out] [--frames 64]

Writes <out>/header.webp (animated: light running down real descent paths into
the minimum), <out>/header-still.webp (the same without motion, for people who
ask their browser for less of it) and <out>/header.json (what was drawn).

The night's date picks the seeds, so a night can be redrawn exactly. If a
network fails to fit its data perfectly the next seed is tried, and the caption
says which seed was drawn.
"""

import argparse
import datetime as dt
import json
import os
import sys
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import flow  # noqa: E402
import net  # noqa: E402

FONTS = os.path.join(HERE, "..", "fonts")
W, H = 1000, 400  # the design, in CSS pixels; drawn at 2x
SCALE = 2
GRID = (1000, 400)  # one network per grid cell
SPAN = 11.5  # how far the plane reaches along u; v reaches SPAN / 2.5
AT = 0.71  # where across the header the trained network sits
RED, ASH = (255, 34, 44), (140, 125, 121)


# ----------------------------------------------------------------------------
def compute(night, log):
    """Train, slice, descend. Returns everything the drawing needs."""
    for attempt in range(8):
        seed = night + 1000 * attempt
        x, y = net.checkerboard(seed)
        t = time.time()
        ps, loss, acc = net.train(net.init(seed + 1), x, y)
        log(f"seed {seed}: trained in {time.time() - t:.1f}s, loss {loss:.2e}, accuracy {acc:.3f}")
        if acc == 1.0 and loss < 1e-3:
            break
    u, v = net.direction(ps, seed + 11), net.direction(ps, seed + 12)
    alphas = np.linspace(-AT * SPAN, (1 - AT) * SPAN, GRID[0])
    betas = np.linspace(-SPAN / 5, SPAN / 5, GRID[1])
    t = time.time()
    L = net.grid(ps, u, v, x, y, alphas, betas)
    log(f"loss at {L.size:,} networks in {time.time() - t:.1f}s")
    t = time.time()
    dens, n, _ = flow.descend(L, seeds=8, scale=SCALE, rng=np.random.default_rng(seed))
    log(f"{n:,} descents in {time.time() - t:.1f}s")
    iy, ix = np.unravel_index(np.argmin(L), L.shape)
    # For the moving light: whole paths from starts spread over the rose
    # (an ellipse around the minimum; the short paths of the fringe are left out).
    rng = np.random.default_rng(seed + 7)
    r, th = np.sqrt(rng.random(6000)), rng.random(6000) * 2 * np.pi
    starts = np.stack([ix + r * np.cos(th) * 0.27 * GRID[0], iy + r * np.sin(th) * 0.48 * GRID[1]], 1)
    starts = starts[(starts[:, 0] > 1) & (starts[:, 0] < GRID[0] - 2) & (starts[:, 1] > 1) & (starts[:, 1] < GRID[1] - 2)]
    paths = flow.trace(L, starts)
    return dict(seed=seed, loss=loss, acc=acc, weights=net.count(ps), descents=n, dens=dens, paths=paths,
                minimum=((ix + 0.5) * SCALE, (iy + 0.5) * SCALE), grid=L.size)


# ----------------------------------------------------------------------------
def smoothstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def blur(a, sigma):
    """Separable Gaussian blur of a 2D float array."""
    r = int(3 * sigma)
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    a = np.apply_along_axis(lambda m: np.convolve(m, k, mode="same"), 1, a)
    return np.apply_along_axis(lambda m: np.convolve(m, k, mode="same"), 0, a)


def background(c):
    """Pitch black, a red glow around the minimum, the landscape over it, faded
    out under the name."""
    w, h = W * SCALE, H * SCALE
    rgb, cover = flow.tone(c["dens"], lift=0.38)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    mx, my = c["minimum"]
    # The glow: the banner's radial gradient, in pixels.
    d = np.hypot((xx - mx) / (480 * SCALE), (yy - my) / (300 * SCALE))
    a, at = 0.5, [0, 0.45, 0.72, 1.0]
    glow = np.stack([np.interp(d, at, [150 * a, 90 * a / 2, 40 * a / 6, 0]),
                     np.zeros_like(d),
                     np.interp(d, at, [12 * a, 8 * a / 2, 4 * a / 6, 0])], -1) / 255
    art = rgb * cover[..., None]
    bloom = np.stack([blur(art[..., i], 3.0 * SCALE) for i in range(3)], -1) * 0.35
    fade = smoothstep(400 * SCALE, 580 * SCALE, xx)[..., None]
    out = glow
    for layer in (art * fade, bloom * fade):
        out = 1 - (1 - out) * (1 - layer)  # screen
    return np.clip(out, 0, 1)


def tracked(draw, xy, text, font, fill, tracking):
    """Text with letter-spacing (Pillow has none): one character at a time."""
    x, y = xy
    for ch in text:
        draw.text((x, y), ch, font=font, fill=fill)
        x += font.getlength(ch) + tracking


def caption(img, c, night):
    """The night's caption, under the tagline: what was drawn, in numbers."""
    d = ImageDraw.Draw(img)
    bold = ImageFont.truetype(os.path.join(FONTS, "JetBrainsMono-Bold.ttf"), 10.5 * SCALE)
    mono = ImageFont.truetype(os.path.join(FONTS, "JetBrainsMono-Regular.ttf"), 10.5 * SCALE)
    sup = "".join("⁰¹²³⁴⁵⁶⁷⁸⁹"[int(ch)] for ch in str(c["weights"]))
    lines = [
        (f"LOSS LANDSCAPE · {night.strftime('%-d %b %Y').upper()}", bold, RED, 0.3),
        (f"tanh MLP 16×32, trained that day   L: R{sup} → R", mono, ASH, 0.06),
        (f"{c['descents'] / 1e6:.1f}M descents across its loss   seed {c['seed']}", mono, ASH, 0.06),
    ]
    y = 318 * SCALE
    for text, font, fill, track in lines:
        tracked(d, (41 * SCALE, y), text, font, fill, track * 10.5 * SCALE)
        y += 19 * SCALE


# ----------------------------------------------------------------------------
def comets(c, count=700, rng=None):
    """Long descent paths (they run down the veins, where paths merge),
    resampled to even steps."""
    rng = rng or np.random.default_rng(c["seed"])
    out = []
    for p in c["paths"]:
        if len(p) < 120:
            continue
        seg = np.hypot(*np.diff(p, axis=0).T)
        s = np.concatenate([[0], np.cumsum(seg)])
        even = np.arange(0, s[-1], 0.5)
        out.append(np.stack([np.interp(even, s, p[:, 0]), np.interp(even, s, p[:, 1])], 1) * SCALE)
    rng.shuffle(out)
    return out[:count]


def frame(base, paths, phases, t, tail=36):
    """The background plus each path's light at time t (0..1 of the loop)."""
    h, w = base.shape[:2]
    acc = np.zeros((h, w), np.float32)
    xs, ys, ws = [], [], []
    for p, ph in zip(paths, phases):
        u = (t + ph) % 1.0
        head = u * (len(p) - 1)
        k = np.arange(tail)
        idx = head - k * 1.0
        ok = idx >= 0
        idx = idx[ok]
        env = smoothstep(0.0, 0.12, u) * (1 - smoothstep(0.86, 1.0, u))
        i0 = np.floor(idx).astype(int)
        f = idx - i0
        i1 = np.minimum(i0 + 1, len(p) - 1)
        pts = p[i0] * (1 - f[:, None]) + p[i1] * f[:, None]
        xs.append(pts[:, 0]); ys.append(pts[:, 1]); ws.append(env * (1 - k[ok] / tail) ** 1.6)
    if xs:
        x, y, wt = np.concatenate(xs), np.concatenate(ys), np.concatenate(ws)
        x0, y0 = np.floor(x - 0.5).astype(int), np.floor(y - 0.5).astype(int)
        fx, fy = x - 0.5 - x0, y - 0.5 - y0
        ok = (x0 >= 0) & (y0 >= 0) & (x0 < w - 1) & (y0 < h - 1)
        for dx, dy, kw in ((0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)), (0, 1, (1 - fx) * fy), (1, 1, fx * fy)):
            np.add.at(acc, (y0[ok] + dy, x0[ok] + dx), (kw * wt)[ok])
    core = np.clip(acc, 0, 1.5)
    halo = blur(acc, 2.2)
    light = np.clip(core * 0.9 + halo * 2.4, 0, 2)
    col = np.array([1.0, 0.36, 0.30], np.float32)
    out = base + light[..., None] * col + np.clip(core - 0.6, 0, 1)[..., None] * 0.6
    return np.clip(out, 0, 1)


def main():
    ap = argparse.ArgumentParser()
    # The day in Abu Dhabi (UTC+4), where the workflow runs it just after midnight.
    ap.add_argument("--date", default=dt.datetime.now(dt.timezone(dt.timedelta(hours=4))).strftime("%Y-%m-%d"))
    ap.add_argument("--out", default="out")
    ap.add_argument("--frames", type=int, default=64)
    ap.add_argument("--fps", type=float, default=16)
    a = ap.parse_args()
    night = dt.datetime.strptime(a.date, "%Y-%m-%d")
    os.makedirs(a.out, exist_ok=True)
    log = lambda s: print(s, flush=True)  # noqa: E731
    t0 = time.time()
    c = compute(int(night.strftime("%Y%m%d")), log)

    base = background(c)
    overlay = Image.open(os.path.join(HERE, "overlay.png")).convert("RGBA")
    still = Image.fromarray((base * 255).round().astype(np.uint8)).convert("RGBA")
    still.alpha_composite(overlay)
    caption(still, c, night)
    still = still.convert("RGB")
    still.save(os.path.join(a.out, "header-still.webp"), quality=90, method=6)

    paths = comets(c)
    phases = np.random.default_rng(c["seed"]).random(len(paths))
    frames = []
    for f in range(a.frames):
        img = Image.fromarray((frame(base, paths, phases, f / a.frames) * 255).round().astype(np.uint8)).convert("RGBA")
        img.alpha_composite(overlay)
        caption(img, c, night)
        frames.append(img.convert("RGB"))
    frames[0].save(os.path.join(a.out, "header.webp"), save_all=True, append_images=frames[1:],
                   duration=round(1000 / a.fps), loop=0, quality=82, method=4, allow_mixed=True, minimize_size=True)
    info = {k: c[k] for k in ("seed", "loss", "acc", "weights", "descents", "grid")}
    info.update(date=a.date, comets=len(paths), frames=a.frames, seconds=round(time.time() - t0, 1),
                bytes={n: os.path.getsize(os.path.join(a.out, n)) for n in ("header.webp", "header-still.webp")})
    json.dump(info, open(os.path.join(a.out, "header.json"), "w"), indent=1)
    log(json.dumps(info))


if __name__ == "__main__":
    main()
