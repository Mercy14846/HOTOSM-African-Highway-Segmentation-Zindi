"""Convert SpaceNet 3 roads (CC BY-SA 4.0, organiser-approved external data) into the
competition's layout: 256x256 PNG crops + Train.csv with pixel-coordinate WKT centrelines.

    python scripts/prep_spacenet.py --src <extracted AOI folder> --out <output folder>

Only used for pretraining; it never touches the competition test imagery.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys

import cv2
import numpy as np
import pandas as pd
import rasterio
from rasterio.warp import transform as warp_transform
from shapely.geometry import LineString, box, shape
from shapely.ops import unary_union

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.data import lines_to_wkt  # noqa: E402

CROP = 256


def to_uint8(img: np.ndarray) -> np.ndarray:
    """16-bit pan-sharpened RGB -> 8-bit with a per-image 1-99 percentile stretch."""
    out = np.zeros(img.shape, np.uint8)
    valid = img.sum(0) > 0
    for b in range(img.shape[0]):
        v = img[b][valid]
        if v.size == 0:
            continue
        lo, hi = np.percentile(v, (1, 99))
        out[b] = np.clip((img[b].astype(np.float32) - lo) / max(hi - lo, 1) * 255, 0, 255).astype(np.uint8)
    return out


def pixel_lines(geojson_path, ds):
    feats = json.load(open(geojson_path)).get("features", [])
    inv = ~ds.transform
    lines = []
    for f in feats:
        if not f.get("geometry"):
            continue
        g = shape(f["geometry"])
        parts = list(g.geoms) if g.geom_type == "MultiLineString" else [g] if g.geom_type == "LineString" else []
        for p in parts:
            if p.is_empty or len(p.coords) < 2:
                continue
            xs, ys = zip(*[c[:2] for c in p.coords])
            if ds.crs and ds.crs.to_epsg() != 4326:
                xs, ys = warp_transform("EPSG:4326", ds.crs, xs, ys)
            cols, rows = zip(*[inv * (x, y) for x, y in zip(xs, ys)])
            lines.append(LineString(list(zip(cols, rows))))
    return lines


def pixel_size_m(ds):
    """Ground size (x, y) of one pixel in metres. Geographic rasters have square pixels in
    degrees, which are narrower east-west than north-south away from the equator."""
    if ds.crs and ds.crs.is_geographic:
        lat = (ds.bounds.top + ds.bounds.bottom) / 2
        return abs(ds.transform.a) * 111320 * np.cos(np.radians(lat)), abs(ds.transform.e) * 110950
    return abs(ds.transform.a), abs(ds.transform.e)


def make_square(rgb, lines, mx, my):
    """Resample so pixels are square on the ground (my metres each), scaling line coords to match."""
    sx = mx / my
    if abs(sx - 1) < 0.02:
        return rgb, lines
    H, W = rgb.shape[:2]
    newW = int(round(W * sx))
    rgb = cv2.resize(rgb, (newW, H), interpolation=cv2.INTER_AREA)
    sx = newW / W
    lines = [LineString([(x * sx, y) for x, y in l.coords]) for l in lines]
    return rgb, lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max_nodata", type=float, default=0.2)
    ap.add_argument("--prefix", default="SN3K", help="tile-ID prefix; image numbers repeat across cities")
    a = ap.parse_args()
    os.makedirs(os.path.join(a.out, "images"), exist_ok=True)
    tifs = sorted(glob.glob(os.path.join(a.src, "**", "PS-RGB", "*.tif"), recursive=True))
    gjs = {re.search(r"img(\d+)", os.path.basename(p)).group(1): p
           for p in glob.glob(os.path.join(a.src, "**", "geojson_roads", "*.geojson"), recursive=True)}
    print(len(tifs), "images,", len(gjs), "road files")
    rows = []
    for t in tifs:
        img_id = re.search(r"img(\d+)", os.path.basename(t)).group(1)
        if img_id not in gjs:
            continue
        with rasterio.open(t) as ds:
            img = to_uint8(ds.read([1, 2, 3]))
            lines = pixel_lines(gjs[img_id], ds)
            mx, my = pixel_size_m(ds)
        rgb, lines = make_square(img.transpose(1, 2, 0), lines, mx, my)
        mpp = my if abs(mx / my - 1) >= 0.02 else mx
        H, W = rgb.shape[:2]
        net = unary_union(lines) if lines else None
        ys = np.linspace(0, H - CROP, max(1, int(np.ceil(H / CROP))), dtype=int)
        xs = np.linspace(0, W - CROP, max(1, int(np.ceil(W / CROP))), dtype=int)
        for y0 in ys:
            for x0 in xs:
                crop = rgb[y0:y0 + CROP, x0:x0 + CROP]
                if (crop.sum(2) == 0).mean() > a.max_nodata:
                    continue
                parts = []
                if net is not None:
                    clip = net.intersection(box(x0, y0, x0 + CROP, y0 + CROP))
                    geoms = getattr(clip, "geoms", [clip])
                    for g in geoms:
                        if g.geom_type == "LineString" and not g.is_empty and g.length > 0:
                            parts.append(np.asarray(g.coords)[:, :2] - [x0, y0])
                cid = f"{a.prefix}_{img_id}_{y0}_{x0}"
                cv2.imwrite(os.path.join(a.out, "images", cid + ".png"), cv2.cvtColor(crop, cv2.COLOR_RGB2BGR))
                rows.append({"ID": cid, "geometry": lines_to_wkt(parts), "metres_per_pixel": round(mpp, 4)})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(a.out, "Train.csv"), index=False)
    print(f"wrote {len(df)} crops, {(df.geometry == 'MULTILINESTRING EMPTY').mean():.1%} empty, mpp ~{df.metres_per_pixel.median()}")


if __name__ == "__main__":
    main()
