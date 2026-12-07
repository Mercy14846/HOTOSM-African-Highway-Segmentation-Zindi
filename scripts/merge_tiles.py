"""Join the per-city Train.csv files from prep_spacenet.py into one at the parent folder.

    python scripts/merge_tiles.py <sn3_all>
"""
import glob
import os
import sys

import pandas as pd

root = sys.argv[1]
parts = sorted(glob.glob(os.path.join(root, "*", "Train.csv")))  # alphabetical city order
df = pd.concat([pd.read_csv(p) for p in parts], ignore_index=True)
df.to_csv(os.path.join(root, "Train.csv"), index=False)
print(f"{len(parts)} cities, {len(df)} tiles")
