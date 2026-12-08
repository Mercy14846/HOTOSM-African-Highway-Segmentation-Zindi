"""Local re-implementation of the leaderboard metric's main term.

Buffered centreline F1 (50% of the score): a predicted centreline pixel is a true
positive if it lies within 1 metre of a reference centreline, and vice versa for
recall. Counts are pooled across all tiles (micro F1).

APLS (30%) and TOPO (20%) are not reproduced exactly here; `apls_proxy` gives a
cheap connectivity signal for comparing post-processing settings.
"""
from __future__ import annotations

import cv2
import networkx as nx
import numpy as np

from .data import draw_lines

UPS = 4


def _raster(lines, w, h):
    return draw_lines(lines, max(w, h) * UPS, UPS, 1).astype(bool)


class BufferedF1:
    def __init__(self, tol_m: float = 1.0):
        self.tol_m = tol_m
        self.tp_p = self.n_p = self.tp_r = self.n_r = 0

    def update(self, pred_lines, gt_lines, w, h, mpp):
        P, G = _raster(pred_lines, w, h), _raster(gt_lines, w, h)
        tol = self.tol_m / mpp * UPS
        if P.any():
            dG = cv2.distanceTransform((~G).astype(np.uint8), cv2.DIST_L2, 5) if G.any() else np.full(P.shape, 1e9, np.float32)
            self.tp_p += int((dG[P] <= tol).sum()); self.n_p += int(P.sum())
        if G.any():
            dP = cv2.distanceTransform((~P).astype(np.uint8), cv2.DIST_L2, 5) if P.any() else np.full(G.shape, 1e9, np.float32)
            self.tp_r += int((dP[G] <= tol).sum()); self.n_r += int(G.sum())

    def compute(self):
        p = self.tp_p / self.n_p if self.n_p else 0.0
        r = self.tp_r / self.n_r if self.n_r else 0.0
        f = 2 * p * r / (p + r) if p + r else 0.0
        return {"precision": p, "recall": r, "f1": f}


def _densify(line, step=2.0):
    """Insert points so consecutive vertices are at most `step` px apart (original vertices kept)."""
    p = np.asarray(line, float)
    out = [p[:1]]
    for a, b in zip(p[:-1], p[1:]):
        n = max(1, int(np.ceil(np.hypot(*(b - a)) / step)))
        out.append(a + (b - a) * (np.arange(1, n + 1) / n)[:, None])
    return np.vstack(out)


def _graph(lines):
    g = nx.Graph()
    for l in lines:
        pts = [tuple(np.round(p, 1)) for p in l]
        for a, b in zip(pts[:-1], pts[1:]):
            g.add_edge(a, b, w=float(np.hypot(a[0] - b[0], a[1] - b[1])))
    return g


def apls_proxy(pred_lines, gt_lines, n_pairs: int = 30, snap_px: float = 8.0, seed: int = 0) -> float | None:

    G = _graph(gt_lines)
    if G.number_of_nodes() < 2:
        return None
    P = _graph([_densify(l) for l in pred_lines])  # so GT nodes can snap anywhere along a predicted road
    if P.number_of_nodes() == 0:
        return 0.0
    rng = np.random.default_rng(seed)
    gn = list(G.nodes); pn = np.array(list(P.nodes))
    scores = []
    for _ in range(n_pairs):
        a, b = (gn[i] for i in rng.choice(len(gn), 2, replace=False))
        try:
            lg = nx.shortest_path_length(G, a, b, weight="w")
        except nx.NetworkXNoPath:
            continue
        if lg <= 0:
            continue
        da = np.hypot(*(pn - a).T); db = np.hypot(*(pn - b).T)
        if da.min() > snap_px or db.min() > snap_px:
            scores.append(0.0); continue
        pa, pb = tuple(pn[da.argmin()]), tuple(pn[db.argmin()])
        try:
            lp = nx.shortest_path_length(P, pa, pb, weight="w")
            scores.append(max(0.0, 1 - abs(lg - lp) / lg))
        except nx.NetworkXNoPath:
            scores.append(0.0)
    return float(np.mean(scores)) if scores else None
