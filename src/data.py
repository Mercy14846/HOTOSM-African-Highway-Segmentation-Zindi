"""Data loading, target rasterisation and the PyTorch dataset."""
from __future__ import annotations

import glob
import os
from functools import lru_cache

import albumentations as A
import cv2
import numpy as np
import pandas as pd
import torch
from shapely import wkt
from shapely.geometry import LineString, MultiLineString

ID_COL = "ID"
GEOM_COL = "geometry"
MPP_COL = "metres_per_pixel"
GROUP_CANDIDATES = ["city", "region", "location", "area", "source", "country"]


# --------------------------------------------------------------------------- io
def index_images(root: str) -> dict[str, str]:
    """Map tile ID -> png path, searching every folder under root."""
    paths = glob.glob(os.path.join(root, "**", "*.png"), recursive=True)
    return {os.path.splitext(os.path.basename(p))[0]: p for p in paths}


def read_rgb(path: str) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def find_file(root: str, name: str) -> str:
    hits = sorted(glob.glob(os.path.join(root, "**", name), recursive=True), key=len)
    if not hits:
        raise FileNotFoundError(f"{name} not found under {root}")
    return hits[0]


def find_group_col(df: pd.DataFrame) -> str | None:
    for c in df.columns:
        if c.lower() in GROUP_CANDIDATES:
            return c
    return None


def parse_lines(geom: str | float) -> list[np.ndarray]:
    """WKT (MULTI)LINESTRING -> list of (N, 2) float arrays in pixel coords."""
    if not isinstance(geom, str) or not geom.strip() or "EMPTY" in geom.upper():
        return []
    g = wkt.loads(geom)
    if isinstance(g, LineString):
        parts = [g]
    elif isinstance(g, MultiLineString):
        parts = list(g.geoms)
    else:  # GeometryCollection etc.
        parts = [p for p in getattr(g, "geoms", []) if isinstance(p, LineString)]
    return [np.asarray(p.coords, dtype=np.float64)[:, :2] for p in parts if len(p.coords) >= 2]


def lines_to_wkt(lines: list[np.ndarray], ndigits: int = 2) -> str:
    lines = [l for l in lines if len(l) >= 2]
    if not lines:
        return "MULTILINESTRING EMPTY"
    parts = []
    for l in lines:
        pts = ", ".join(f"{round(float(x), ndigits):g} {round(float(y), ndigits):g}" for x, y in l)
        parts.append(f"({pts})")
    return "MULTILINESTRING (" + ", ".join(parts) + ")"


# --------------------------------------------------------------------- raster
SHIFT = 4  # cv2 sub-pixel precision bits


def draw_lines(lines: list[np.ndarray], size: int, scale: float, thickness: int) -> np.ndarray:
    """Rasterise centrelines into a size x size mask.

    Geometry uses continuous coords with (0, 0) at the top-left *corner* (pixel i spans
    [i, i+1)); cv2 puts integer coords at pixel centres, hence the -0.5.
    """
    m = np.zeros((size, size), np.uint8)
    pts = [np.round((l * scale - 0.5) * (1 << SHIFT)).astype(np.int32).reshape(-1, 1, 2) for l in lines]
    if pts:
        cv2.polylines(m, pts, False, 1, thickness=max(1, int(thickness)), lineType=cv2.LINE_8, shift=SHIFT)
    return m


def road_targets(lines, size, scale, mpp, width_m=4.0, core_m=1.5):
    """Two-channel target: [road band ~width_m wide, thin centreline core].

    Widths are set in metres so tiles of different ground resolution get comparable labels.
    """
    px_per_m = scale / max(mpp, 1e-6)
    band = draw_lines(lines, size, scale, round(width_m * px_per_m))
    core = draw_lines(lines, size, scale, max(1, round(core_m * px_per_m)))
    return np.stack([band, core], 0).astype(np.float32)


# -------------------------------------------------------------------- dataset
def train_aug(size: int) -> A.Compose:
    return A.Compose([
        A.D4(p=1.0),
        A.RandomResizedCrop(size=(size, size), scale=(0.6, 1.0), ratio=(0.9, 1.1), p=0.5),
        A.OneOf([
            A.RandomBrightnessContrast(0.25, 0.25),
            A.HueSaturationValue(15, 25, 15),
            A.RandomGamma((70, 140)),
            A.CLAHE(),
        ], p=0.8),
        A.OneOf([A.GaussianBlur(blur_limit=(3, 5)), A.GaussNoise(), A.ImageCompression(quality_range=(50, 95))], p=0.4),
        A.ToGray(p=0.05),
    ])


class RoadDataset(torch.utils.data.Dataset):
    def __init__(self, df: pd.DataFrame, img_index: dict[str, str], size: int = 512,
                 train: bool = True, width_m: float = 4.0, core_m: float = 1.5):
        self.df = df.reset_index(drop=True)
        self.img_index = img_index
        self.size = size
        self.train = train
        self.width_m, self.core_m = width_m, core_m
        self.aug = train_aug(size) if train else None
        self.mean = np.array([0.485, 0.456, 0.406], np.float32) * 255
        self.std = np.array([0.229, 0.224, 0.225], np.float32) * 255

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        img = read_rgb(self.img_index[r[ID_COL]])
        h, w = img.shape[:2]
        scale = self.size / w
        img = cv2.resize(img, (self.size, self.size), interpolation=cv2.INTER_CUBIC)
        lines = parse_lines(r.get(GEOM_COL))
        tgt = road_targets(lines, self.size, scale, float(r[MPP_COL]), self.width_m, self.core_m)
        if self.aug is not None:
            out = self.aug(image=img, masks=[tgt[0], tgt[1]])
            img, tgt = out["image"], np.stack(out["masks"], 0)
        x = ((img.astype(np.float32) - self.mean) / self.std).transpose(2, 0, 1)
        return torch.from_numpy(x), torch.from_numpy(np.ascontiguousarray(tgt)), i


def normalise(img: np.ndarray) -> np.ndarray:
    mean = np.array([0.485, 0.456, 0.406], np.float32) * 255
    std = np.array([0.229, 0.224, 0.225], np.float32) * 255
    return ((img.astype(np.float32) - mean) / std).transpose(2, 0, 1)
