"""Make a tiny fake dataset with the competition's file layout, for smoke-testing the pipeline.

    python scripts/make_synthetic.py data_synth
"""
import os
import sys

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.data import lines_to_wkt  # noqa: E402


def tile(rng):
    img = (rng.normal(90, 20, (256, 256, 3))).clip(0, 255).astype(np.uint8)
    lines = []
    for _ in range(rng.integers(0, 4)):
        pts = np.cumsum(rng.uniform(-60, 60, (4, 2)), 0) + rng.uniform(40, 216, 2)
        pts = pts.clip(0, 256)
        lines.append(pts)
        cv2.polylines(img, [pts.astype(np.int32).reshape(-1, 1, 2)], False, (200, 200, 190), 7)
    return img, lines


def main(out):
    rng = np.random.default_rng(0)
    for split, n in (("train", 48), ("test", 12)):
        os.makedirs(os.path.join(out, split, "images"), exist_ok=True)
        rows = []
        for i in range(n):
            tid = f"ID_{split[:2]}{i:05d}"
            img, lines = tile(rng)
            cv2.imwrite(os.path.join(out, split, "images", tid + ".png"), img)
            rows.append({"ID": tid, "geometry": lines_to_wkt(lines), "metres_per_pixel": 0.5,
                         "city": ["A", "B", "C"][i % 3]})
        df = pd.DataFrame(rows)
        if split == "train":
            df.to_csv(os.path.join(out, "Train.csv"), index=False)
        else:
            df[["ID", "metres_per_pixel"]].to_csv(os.path.join(out, "Test.csv"), index=False)
            df.assign(geometry="MULTILINESTRING EMPTY", metres_per_pixel="")[["ID", "geometry", "metres_per_pixel"]] \
              .to_csv(os.path.join(out, "SampleSubmission.csv"), index=False)
    print("synthetic data in", out)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data_synth")
