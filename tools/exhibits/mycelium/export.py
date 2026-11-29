"""Records Mycelium's trained rosette model growing from one cell, losing its
right half, and growing back -- the project's own simulation and renderer.

  cd ../Mycelium && PYTHONPATH=src .venv/bin/python <this file> <out.npz>

The run is the one the project's README describes for its anchor model, with
the rosette in place of the ring: Simulation(seed=123, size=32,
update_probability=0.5), 256 steps, erase x 16-31, 256 more steps.
"""
import json
import sys

import numpy as np

from mycelium_nca.model_io import load_model
from mycelium_nca.numpy_sim import render_rgba
from mycelium_nca.replay import Simulation

model = sys.argv[2] if len(sys.argv) > 2 else "rosette-regeneration"
document = load_model(f"models/{model}.json")
weights = document["weights"]
sim = Simulation(weights, seed=123, size=32, update_probability=0.5, model_hash=document["weights_hash"])
frames, steps = [render_rgba(sim.state)], [0]
for phase in ("grow", "regrow"):
    if phase == "regrow":
        sim.apply({"type": "erase", "shape": "rectangle", "x": 16, "y": 0, "width": 16, "height": 32})
        frames.append(render_rgba(sim.state))
        steps.append(-sim.step_count)  # negative: the frame right after the cut
    for _ in range(64):
        sim.advance(4)
        frames.append(render_rgba(sim.state))
        steps.append(sim.step_count)
np.savez_compressed(sys.argv[1], frames=np.array(frames), steps=np.array(steps), model=model)
print(json.dumps({"model": model, "frames": len(frames), "shape": list(np.array(frames).shape), "dtype": str(np.array(frames).dtype), "status": sim.status}))
