"""Grid-search post-processing on saved out-of-fold probabilities.

    python tune_post.py --data data --oof outputs/*_oof.npz

Prints the best PostCfg; pass the winning values to predict.py.
"""
from __future__ import annotations

import argparse
import glob
import itertools
import json
import os

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from src.data import GEOM_COL, ID_COL, MPP_COL, find_file, parse_lines
from src.graph import PostCfg, prob_to_lines
from src.metric import BufferedF1, apls_proxy


def score(cfg, alpha, items):
    met = BufferedF1(); ap = []
    for prob, gt, mpp in items:
        p = alpha * prob[0] + (1 - alpha) * prob[1]
        pr = prob_to_lines(p, 256, 256, mpp, cfg)
        met.update(pr, gt, 256, 256, mpp)
        s = apls_proxy(pr, gt)
        if s is not None:
            ap.append(s)
    r = met.compute()
    r["apls_proxy"] = float(np.mean(ap)) if ap else 0.0
    r["combo"] = 0.5 * r["f1"] + 0.5 * r["apls_proxy"]  # APLS+TOPO both reward connectivity
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--oof", nargs="+", default=sorted(glob.glob("outputs/*_oof.npz")))
    ap.add_argument("--sample", type=int, default=1500)
    a = ap.parse_args()
    df = pd.read_csv(find_file(a.data, "Train.csv")).set_index(ID_COL)
    items = []
    for f in a.oof:
        z = np.load(f)
        for k in z.files:
            items.append((z[k].astype(np.float32), parse_lines(df.at[k, GEOM_COL]), float(df.at[k, MPP_COL])))
    rng = np.random.default_rng(0)
    if len(items) > a.sample:
        items = [items[i] for i in rng.choice(len(items), a.sample, replace=False)]
    print("tiles:", len(items))

    grid = {
        "thr": [0.3, 0.4, 0.5, 0.6],
        "alpha": [1.0, 0.6],
        "spur_m": [3.0, 6.0, 10.0],
        "gap_m": [0.0, 8.0, 15.0],
        "edge_m": [0.0, 4.0, 8.0],
    }
    combos = list(itertools.product(*grid.values()))
    def run(c):
        d = dict(zip(grid, c)); alpha = d.pop("alpha")
        return d | {"alpha": alpha}, score(PostCfg(**d), alpha, items)
    res = Parallel(n_jobs=-1, verbose=5)(delayed(run)(c) for c in combos)
    res.sort(key=lambda r: -r[1]["combo"])
    for p, r in res[:10]:
        print(json.dumps(p), {k: round(v, 4) for k, v in r.items()})
    json.dump(res[0][0], open("outputs/best_post.json", "w"), indent=1)
    print("saved outputs/best_post.json")


if __name__ == "__main__":
    main()
