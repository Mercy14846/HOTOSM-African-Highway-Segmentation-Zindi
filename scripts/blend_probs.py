"""Weighted average of saved test probabilities (predict.py --save_probs).

    python scripts/blend_probs.py --probs a.npz b.npz --weights 0.3 0.7 --out blend.npz
"""
import argparse

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--probs", nargs="+", required=True)
ap.add_argument("--weights", nargs="+", type=float, required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
assert len(a.probs) == len(a.weights) and abs(sum(a.weights) - 1) < 1e-6, "one weight per file, summing to 1"
zs = [np.load(p) for p in a.probs]
assert all(set(z.files) == set(zs[0].files) for z in zs), "files hold different tiles"
out = {k: sum(w * z[k].astype(np.float32) for w, z in zip(a.weights, zs)).astype(np.float16) for k in zs[0].files}
np.savez_compressed(a.out, **out)
print(f"wrote {a.out}: {len(out)} tiles")
