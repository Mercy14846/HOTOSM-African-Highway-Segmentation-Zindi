"""Train one fold.  Example:

    python train.py --data data --fold 0 --epochs 30 --encoder tu-efficientnet_b4

Folds are grouped by city when Train.csv has a city/region column, so validation
measures generalisation to an unseen place (the test set is from unseen regions).
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import GroupKFold, KFold
from tqdm import tqdm

from src.data import GEOM_COL, ID_COL, MPP_COL, RoadDataset, find_file, find_group_col, index_images, parse_lines
from src.graph import PostCfg, prob_to_lines
from src.metric import BufferedF1
from src.model import RoadLoss, build_model, predict_tta


def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)
    os.environ["PYTHONHASHSEED"] = str(s)


def make_folds(df, n_folds, seed, block=200):
    g = find_group_col(df)
    df = df.copy(); df["fold"] = -1
    if g is None and df[ID_COL].str.match(r"ID_\d+$").all():
        # no location column: tile IDs follow the source ordering, so contiguous ID
        # blocks approximate spatial groups and keep neighbouring tiles together
        g = "id_block"
        df[g] = df[ID_COL].str[3:].astype(int) // block
        rng = np.random.default_rng(seed)
        blocks = df[g].unique(); perm = dict(zip(blocks, rng.permutation(len(blocks))))
        df["fold"] = df[g].map(perm) % n_folds
        print(f"folds from {len(blocks)} ID blocks of {block}: {df.fold.value_counts().sort_index().tolist()}")
        return df
    if g is not None and df[g].nunique() >= n_folds:
        splitter = GroupKFold(n_folds).split(df, groups=df[g])
        print(f"folds grouped by '{g}': {df[g].value_counts().to_dict()}")
    else:
        splitter = KFold(n_folds, shuffle=True, random_state=seed).split(df)
        print("no usable group column -> random KFold")
    for f, (_, va) in enumerate(splitter):
        df.loc[va, "fold"] = f
    return df


def evaluate(model, loader, df, dev, cfg, n_tta=1, save_probs=None):
    model.eval()
    met = BufferedF1()
    probs = {}
    for x, _, idx in tqdm(loader, desc="val", leave=False):
        p = predict_tta(model, x.to(dev, non_blocking=True), n_tta).cpu().numpy()
        for pi, i in zip(p, idx.numpy()):
            r = df.iloc[i]
            w = h = 256  # tiles are 256x256; geometry is in those pixels
            gt = parse_lines(r[GEOM_COL])
            pr = prob_to_lines(pi[0], w, h, float(r[MPP_COL]), cfg)
            met.update(pr, gt, w, h, float(r[MPP_COL]))
            if save_probs is not None:
                probs[r[ID_COL]] = pi.astype(np.float16)
    if save_probs is not None:
        np.savez_compressed(save_probs, **probs)
    return met.compute()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--n_folds", type=int, default=3)
    ap.add_argument("--arch", default="unet")
    ap.add_argument("--encoder", default="tu-efficientnet_b4")
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--bs", type=int, default=6)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--enc_lr_mult", type=float, default=1.0, help="LR multiplier for a samroad ViT encoder")
    ap.add_argument("--width_m", type=float, default=4.0)
    ap.add_argument("--cl_weight", type=float, default=0.5)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--deterministic", action="store_true",
                    help="bit-reproducible GPU training (slower); use for final/code-review runs")
    ap.add_argument("--full", action="store_true", help="train on all data (no validation)")
    ap.add_argument("--init", default=None, help="checkpoint to start from (e.g. SpaceNet pretraining)")
    ap.add_argument("--state_dir", default=None, help="save full training state here every epoch and resume from it")
    ap.add_argument("--stop_after", type=int, default=0,
                    help="stop after N epochs while keeping the --epochs LR schedule (use with --full)")
    ap.add_argument("--limit", type=int, default=0, help="debug: use only N tiles")
    a = ap.parse_args()
    seed_all(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cuda":
        torch.backends.cudnn.benchmark = not a.deterministic
        if a.deterministic:
            os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
            torch.backends.cudnn.deterministic = True
            torch.use_deterministic_algorithms(True, warn_only=True)
        # on Windows an over-large batch silently spills into shared RAM and runs ~10x
        # slower; cap memory so it fails loudly with OOM instead
        torch.cuda.set_per_process_memory_fraction(0.95)

    df = pd.read_csv(find_file(a.data, "Train.csv"))
    if a.limit:
        df = df.sample(min(a.limit, len(df)), random_state=a.seed)
    imgs = index_images(a.data)
    df = df[df[ID_COL].isin(imgs)].reset_index(drop=True)
    df = make_folds(df, a.n_folds, a.seed)
    tr = df if a.full else df[df.fold != a.fold]
    va = df[df.fold == a.fold].reset_index(drop=True)

    run = f"{a.arch}_{a.encoder.replace('/', '-')}_{a.size}_" + ("full" if a.full else f"f{a.fold}") + f"_s{a.seed}"
    os.makedirs(a.out, exist_ok=True)
    print(run, "train", len(tr), "val", len(va))

    dl = lambda d, t, bs: torch.utils.data.DataLoader(
        RoadDataset(d, imgs, a.size, train=t, width_m=a.width_m), batch_size=bs, shuffle=t,
        num_workers=a.workers, pin_memory=True, drop_last=t, persistent_workers=a.workers > 0)
    tl = dl(tr, True, a.bs)
    vl = None if a.full else dl(va, False, a.bs * 2)

    model = build_model(a.arch, a.encoder).to(dev)
    if a.init:
        model.load_state_dict(torch.load(a.init, map_location=dev), strict=False)
    crit = RoadLoss(w_cl=a.cl_weight)
    enc = [p for n, p in model.named_parameters() if n.startswith("vit.")]
    rest = [p for n, p in model.named_parameters() if not n.startswith("vit.")]
    groups = [{"params": rest, "lr": a.lr}] + ([{"params": enc, "lr": a.lr * a.enc_lr_mult}] if enc else [])
    opt = torch.optim.AdamW(groups, lr=a.lr, weight_decay=1e-4)
    steps = a.epochs * len(tl)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, [g["lr"] for g in groups], total_steps=steps, pct_start=0.05)
    scaler = torch.amp.GradScaler(enabled=dev == "cuda")
    cfg = PostCfg()
    best, log, start = -1, [], 0
    state = os.path.join(a.state_dir, run + "_state.pt") if a.state_dir else None
    if state:
        os.makedirs(a.state_dir, exist_ok=True)
    if state and os.path.exists(state):
        st = torch.load(state, map_location="cpu", weights_only=False)
        model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"]); scaler.load_state_dict(st["scaler"])
        best, log, start = st["best"], st["log"], st["epoch"] + 1
        torch.manual_seed(a.seed + start)  # new shuffles/augmentations, not epoch 0's again
        del st
        print("resumed at epoch", start)
    for ep in range(start, a.epochs):
        model.train(); t0 = time.time(); tot = 0
        for x, y, _ in tqdm(tl, desc=f"ep{ep}", leave=False):
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=dev == "cuda"):
                out = model(x)
            loss = crit(out, y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(opt); scaler.update(); sched.step()
            tot += loss.item()
        rec = {"epoch": ep, "loss": tot / len(tl), "sec": round(time.time() - t0)}
        last = ep == a.epochs - 1
        if vl is not None and (ep % 2 == 1 or last):
            rec.update(evaluate(model, vl, va, dev, cfg))
            if rec["f1"] > best:
                best = rec["f1"]
                torch.save(model.state_dict(), os.path.join(a.out, run + ".pth"))
        elif vl is None:
            torch.save(model.state_dict(), os.path.join(a.out, run + ".pth"))
        log.append(rec); print(json.dumps(rec), flush=True)
        if state:  # write then rename, so a shutdown mid-save cannot corrupt the last good state
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                        "scaler": scaler.state_dict(), "best": best, "log": log, "epoch": ep}, state + ".tmp")
            os.replace(state + ".tmp", state)
        if a.stop_after and ep + 1 >= a.stop_after:
            break
    if vl is not None:
        model.load_state_dict(torch.load(os.path.join(a.out, run + ".pth"), map_location=dev))
        final = evaluate(model, vl, va, dev, cfg, n_tta=8, save_probs=os.path.join(a.out, run + "_oof.npz"))
        print("best ckpt with 8x TTA:", json.dumps(final))
        log.append({"final_tta8": final})
    json.dump(log, open(os.path.join(a.out, run + "_log.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
