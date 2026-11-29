# How the profile's pictures are made

Every picture in the profile README is computed. Nothing is an illustration.

## The header, drawn every night

`landscape/` trains a network and draws its loss landscape. The
[workflow](../.github/workflows/landscape.yml) runs it every night at 00:05 in
Abu Dhabi and publishes the result to the `landscape` branch, which the README
shows. That branch keeps a single commit, so `main` keeps only hand-made
commits.

1. **Train** (`net.py`). The network is a tanh MLP, 2 → 16 × 32 → 2, with
   16,002 weights and no skip connections. It is trained on 512 checkerboard
   points with full-batch Adam for 3,000 steps. The gradients are written by
   hand in NumPy and checked against finite differences. The day's date picks
   the seeds. If a network fails to fit its data perfectly, the next seed is
   tried, and the caption says which seed was drawn.
2. **Slice.** Two random directions are taken through the trained weights,
   each scaled row by row to the norms of the weights it moves (Li et al.,
   *Visualizing the Loss Landscape of Neural Nets*). The training loss is
   computed at 1000 × 400 points of that plane. Each point is a whole network,
   evaluated on all 512 points.
3. **Descend** (`flow.py`). Gradient descent on the log loss starts from 3.2
   million points spread over the plane. The descents run in short steps of
   even length until a step no longer goes down. Every pixel counts the paths
   that cross it. Valleys where descents merge glow, and the ridges between
   them stay dark.
4. **Draw** (`header.py`). The counts are tone-mapped to red. Light runs down
   real descent paths, traced from the area around the minimum. The lettering
   (`overlay.html`, rendered once to `overlay.png`) and the day's caption go
   on top. The header comes as an animated WebP and as a still version for
   browsers set to reduce motion.

```sh
python3 -m venv .venv && .venv/bin/pip install -r tools/landscape/requirements.txt
.venv/bin/python tools/landscape/header.py --date 2026-11-30 --out out
```

It takes about two minutes on eight cores.

## The project cards

Each card shows its project's own output. That output comes from the
project's own code, run from its checkout next to this repository. The
results are saved in `exhibits/` with the commit they came from, then drawn by
`cards/card.html` (layout) and `cards/build.mjs`. The copy is in
`cards/cards.json`.

| Card | What was run | Saved |
| :--- | :--- | :--- |
| Forge | `exhibits/forge/export.py`: Forge's `Experiment`, two spirals, 2,000 Adam steps; its class probability over the plane; its compiler's plan for one training step | `spiral.json` |
| Meridian | The project's recorded campaign, `examples/campaign.json`: seed 7, 800 observations, one experiment | `campaign.json` |
| Mycelium | `exhibits/mycelium/export.py`: the trained rosette model in the project's own simulator, seed 123: 256 steps, the right half erased, 256 more | `rosette.npz`, `frames/` |
| Posterior | The project's CLI, NUTS on `examples/funnel.json` and `funnel-noncentered.json`: 4 chains, 1,000 warm-up and 1,000 draws each, seed 7 | `*.json` (trimmed), `*.csv` |
| Loom | `exhibits/loom/export`, a small Rust program on Loom's engine: Qwen2.5-0.5B (Q4_K_M), greedy, with attention capture; each head's focus is Loom's own heatmap measure | `loom.json` |
| Escapement | `exhibits/escapement/export`, a small Rust program on Escapement's simulator: five nodes, seed 7, a partition and a heal, with the safety checkers on | `escapement.json` |
| Orrery | The project's `qe` shell, native release build, with `.stats on`, on the 1,000,000-row taxi table from its `tools/gen_sample.py` | `query.sql`, `stats.txt` |
| Lucida | The project's `render`: `glass-box` at 16,384 samples per pixel on the GPU, and at 1,024 on both devices with `--noise-floor` | `*.png`, `render.log` |

```sh
cd tools && npm install
node cards/build.mjs          # all eight, into ../assets
node cards/build.mjs loom     # just one
```

Fonts: Fraunces and Mona Sans (the portfolio's) and JetBrains Mono, all under
the SIL Open Font License, with their licences in `fonts/`.
