"""Ensemble + TTA inference -> Zindi submission CSV.

    python predict.py --data data --ckpts outputs/*.pth --post outputs/best_post.json
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re

import cv2
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from src.data import ID_COL, MPP_COL, find_file, index_images, lines_to_wkt, normalise, read_rgb
from src.graph import PostCfg, prob_to_lines
from src.model import build_model, predict_tta


def parse_run(path):
    # "<arch>_<encoder>_<size>_<fold>_s<seed>.pth"
    m = re.match(r"(\w+?)_(.+)_(\d+)_(f\d+|full)_s\d+\.pth$", os.path.basename(path))
    return m.group(1), m.group(2), int(m.group(3))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--ckpts", nargs="+", default=sorted(glob.glob("outputs/*.pth")))
    ap.add_argument("--post", default="outputs/best_post.json")
    ap.add_argument("--tta", type=int, default=8)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--out", default="outputs/submission.csv")
    ap.add_argument("--save_probs", default=None, help="write averaged test probabilities (npz) for re-use")
    ap.add_argument("--load_probs", default=None, help="skip the models and vectorise saved probabilities")
    ap.add_argument("--device", default=None, help="cpu to leave the GPU free for training")
    a = ap.parse_args()
    dev = a.device or ("cuda" if torch.cuda.is_available() else "cpu")

    test = pd.read_csv(find_file(a.data, "Test.csv"))
    sample = pd.read_csv(find_file(a.data, "SampleSubmission.csv"))
    imgs = index_images(a.data)
    post = json.load(open(a.post)) if os.path.exists(a.post) else {}
    alpha = post.pop("alpha", 1.0)
    cfg = PostCfg(**post)
    print("post-processing:", cfg, "alpha", alpha, "| models:", len(a.ckpts))

    mpp = dict(zip(test[ID_COL], test[MPP_COL]))
    ids = list(sample[ID_COL])
    probs = {}
    if a.load_probs:
        z = np.load(a.load_probs); probs = {k: z[k] for k in z.files}; a.ckpts = []
    for ck in a.ckpts:
        arch, enc, size = parse_run(ck)
        model = build_model(arch, enc, pretrained=False).to(dev).eval()
        model.load_state_dict(torch.load(ck, map_location=dev))
        for s in tqdm(range(0, len(ids), a.bs), desc=os.path.basename(ck)):
            batch = ids[s:s + a.bs]
            x = np.stack([normalise(cv2.resize(read_rgb(imgs[i]), (size, size), interpolation=cv2.INTER_CUBIC)) for i in batch])
            p = predict_tta(model, torch.from_numpy(x).to(dev), a.tta).cpu().numpy()
            for i, pi in zip(batch, p):
                if pi.shape[-1] != 512:  # bring every model to a common grid before averaging
                    pi = np.stack([cv2.resize(c, (512, 512), interpolation=cv2.INTER_LINEAR) for c in pi])
                probs[i] = probs.get(i, 0) + pi / len(a.ckpts)
        del model; torch.cuda.empty_cache()

    if a.save_probs:
        for k in probs:  # in place: float16 halves memory, and matches a later --load_probs run exactly
            probs[k] = probs[k].astype(np.float16)
        np.savez_compressed(a.save_probs, **probs)
    rows = []
    for i in tqdm(ids, desc="vectorise"):
        h, w = read_rgb(imgs[i]).shape[:2]
        q = probs[i].astype(np.float32)
        p = alpha * q[0] + (1 - alpha) * q[1]
        rows.append({ID_COL: i, "geometry": lines_to_wkt(prob_to_lines(p, w, h, float(mpp[i]), cfg)), MPP_COL: ""})
    sub = pd.DataFrame(rows)[list(sample.columns)]
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    sub.to_csv(a.out, index=False)
    empty = (sub.geometry == "MULTILINESTRING EMPTY").mean()
    print(f"wrote {a.out}: {len(sub)} rows, {empty:.1%} empty")


if __name__ == "__main__":
    main()
