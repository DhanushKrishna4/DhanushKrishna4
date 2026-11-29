"""Trains Forge on two spirals with its own graph, autodiff and Adam (the NumPy
CPU path the browser also runs), then records what the card shows: the
trained network's class probability over the plane, the training points, the
loss curve, and what Forge's compiler makes of one training step.

  cd ../Forge && PYTHONPATH=src .venv/bin/python <this file> <out.json>
"""
import json
import sys

import numpy as np

from forge_ml.model import Experiment

config = {"dataset": "spiral", "samples": 480, "noise": 0.06, "hidden": [32, 32], "seed": 42, "learningRate": 0.01}
ex = Experiment(config)
losses = []
for _ in range(40):
    ex.cpu_step(50)
    snap = ex.snapshot()
    losses.append({"step": ex.step, "train": snap["metrics"]["trainLoss"], "validation": snap["metrics"]["validationLoss"],
                   "validationAccuracy": snap["metrics"]["validationAccuracy"]})
m = losses[-1]
W = H = 320
xs, ys = np.linspace(-2.1, 2.1, W), np.linspace(-2.1, 2.1, H)
xx, yy = np.meshgrid(xs, ys)
grid = np.column_stack((xx.ravel(), yy.ravel())).astype(np.float32)
# In pieces: Forge caps a tensor at 2^20 elements.
p = np.concatenate([ex.evaluate(grid[i:i + 8192])["probabilities"][:, 1] for i in range(0, len(grid), 8192)]).reshape(H, W)
plan = ex.plan()
out = {
    "config": ex.config, "step": ex.step, "losses": losses,
    "grid": {"width": W, "height": H, "x": [-2.1, 2.1], "y": [-2.1, 2.1], "p1": np.round(p, 4).tolist()},
    "samples": snap["samples"],
    "plan": plan["stats"],
    # The largest fused kernel of the training step, as the compiler wrote it.
    "fused": max(plan["kernels"], key=lambda k: len(k["node_ids"])),
}
json.dump(out, open(sys.argv[1], "w"))
print(json.dumps({"step": ex.step, "final": m, "stats": plan["stats"], "fused_nodes": len(out["fused"]["node_ids"]), "fused_op": out["fused"]["op"]}))
