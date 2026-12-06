"""Probability map -> cleaned road centreline polylines.

Pipeline: threshold -> close small holes -> skeletonise -> trace skeleton into a
pixel graph -> prune short spurs and tiny fragments -> bridge small gaps ->
extend dangling ends to the tile border -> simplify.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree
from shapely.geometry import LineString
from skimage.morphology import remove_small_objects, skeletonize

MAX_VERTICES = 4096  # per-tile limit stated in the starter notebook
NB8 = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


@dataclass
class PostCfg:
    thr: float = 0.5           # probability threshold
    min_area_m2: float = 20.0  # drop blobs smaller than this before skeletonising
    spur_m: float = 6.0        # prune dangling branches shorter than this
    min_len_m: float = 8.0     # drop isolated pieces shorter than this
    gap_m: float = 8.0         # bridge endpoint gaps up to this
    edge_m: float = 4.0        # snap dangling ends within this distance to the tile border
    simplify_px: float = 0.75  # Douglas-Peucker tolerance, original pixels
    thr_low: float = 0.0       # hysteresis: keep pixels above this if connected to > thr (0 = off)
    tjunc_m: float = 0.0       # snap dangling ends onto the side of another road within this (0 = off)


# ------------------------------------------------------------- skeleton graph
def _trace(skel: np.ndarray):
    """Return list of pixel paths [(r, c), ...] covering the skeleton."""
    h, w = skel.shape
    sk = skel.astype(bool)
    k = np.ones((3, 3), np.uint8)
    deg = cv2.filter2D(sk.astype(np.uint8), -1, k, borderType=cv2.BORDER_CONSTANT) - sk.astype(np.uint8)
    deg = np.where(sk, deg, 0)
    is_node = sk & (deg != 2)

    def nbrs(r, c):
        for dr, dc in NB8:
            rr, cc = r + dr, c + dc
            if 0 <= rr < h and 0 <= cc < w and sk[rr, cc]:
                yield rr, cc

    visited_edges = set()
    paths = []
    nodes = list(zip(*np.nonzero(is_node)))
    for n in nodes:
        for nb in nbrs(*n):
            e = (n, nb)
            if e in visited_edges:
                continue
            path = [n, nb]
            visited_edges.add((n, nb)); visited_edges.add((nb, n))
            prev, cur = n, nb
            while not is_node[cur]:
                nxt = None
                for cand in nbrs(*cur):
                    if cand != prev and (cur, cand) not in visited_edges:
                        nxt = cand
                        break
                if nxt is None:
                    break
                visited_edges.add((cur, nxt)); visited_edges.add((nxt, cur))
                path.append(nxt)
                prev, cur = cur, nxt
            paths.append(path)
    # pure loops with no node pixels
    seen = np.zeros_like(sk)
    for p in paths:
        for r, c in p:
            seen[r, c] = True
    rest = sk & ~seen
    while rest.any():
        r0, c0 = map(int, np.argwhere(rest)[0])
        path, prev, cur = [(r0, c0)], None, (r0, c0)
        rest[cur] = False
        while True:
            nxt = next((q for q in nbrs(*cur) if q != prev and rest[q]), None)
            if nxt is None:
                break
            path.append(nxt); rest[nxt] = False
            prev, cur = cur, nxt
        if len(path) > 1:
            path.append(path[0])
            paths.append(path)
    return _merge_junctions(paths, sk & (deg >= 3)), deg


def _merge_junctions(paths, junc):
    """Collapse each blob of touching junction pixels into one node at its centroid,
    dropping the 1-pixel stub edges that run inside a blob."""
    lab, n = ndimage.label(junc, structure=np.ones((3, 3)))
    if n == 0:
        return paths
    cent = ndimage.center_of_mass(junc, lab, range(1, n + 1))
    out = []
    for p in paths:
        la, lb = lab[p[0]], lab[p[-1]]
        if la and la == lb and all(lab[q] == la for q in p):
            continue  # edge entirely inside one junction blob
        p = list(p)
        while len(p) > 2 and la and lab[p[1]] == la:
            p.pop(0)
        while len(p) > 2 and lb and lab[p[-2]] == lb:
            p.pop()
        if la:
            p[0] = cent[la - 1]
        if lb:
            p[-1] = cent[lb - 1]
        out.append(p)
    return out


def _length(pts: np.ndarray) -> float:
    return float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum()) if len(pts) > 1 else 0.0


def _prune(polys: list[np.ndarray], spur_px: float, min_len_px: float) -> list[np.ndarray]:
    """Iteratively drop spurs (edges with a free end shorter than spur_px)."""
    def key(p):
        return (round(float(p[0]), 1), round(float(p[1]), 1))

    for _ in range(3):
        cnt: dict = {}
        for p in polys:
            for e in (key(p[0]), key(p[-1])):
                cnt[e] = cnt.get(e, 0) + 1
        keep = []
        changed = False
        for p in polys:
            a, b = cnt[key(p[0])], cnt[key(p[-1])]
            L = _length(p)
            free_ends = (a == 1) + (b == 1)
            if free_ends == 1 and L < spur_px:
                changed = True
                continue
            if free_ends == 2 and L < min_len_px:
                changed = True
                continue
            keep.append(p)
        polys = keep
        if not changed:
            break
    return polys


def _endpoints(polys):
    def key(p):
        return (round(float(p[0]), 1), round(float(p[1]), 1))
    cnt: dict = {}
    for p in polys:
        for e in (key(p[0]), key(p[-1])):
            cnt[e] = cnt.get(e, 0) + 1
    out = []
    for i, p in enumerate(polys):
        for end, nb in ((0, 1), (-1, -2)):
            if cnt[key(p[end])] == 1:
                d = p[end] - p[nb if len(p) > 1 else end]
                n = np.linalg.norm(d)
                out.append((i, p[end].copy(), d / n if n > 0 else d))
    return out


def _bridge(polys, gap_px):
    """Join dangling ends that point at each other (or at another road) within gap_px."""
    if gap_px <= 0 or not polys:
        return polys
    ends = _endpoints(polys)
    if len(ends) < 2:
        return polys
    tree = cKDTree(np.array([e[1] for e in ends]))
    used = set()
    new = []
    for a in range(len(ends)):
        if a in used:
            continue
        ia, pa, da = ends[a]
        best, bd = None, gap_px
        for b in tree.query_ball_point(pa, gap_px):
            if b == a or b in used:
                continue
            ib, pb, db = ends[b]
            if ib == ia:
                continue
            v = pb - pa
            d = np.linalg.norm(v)
            if d == 0 or d > bd:
                continue
            # the gap should continue the direction of the first end
            if np.dot(v / d, da) < 0.5:
                continue
            best, bd = b, d
        if best is not None:
            used.update({a, best})
            new.append(np.stack([pa, ends[best][1]]))
    return polys + new


def _snap_tjunctions(polys, gap_px):
    """Join a dangling end to the nearest point on another polyline's side (T-junction),
    splitting that polyline there so the joint is a real graph node."""
    if gap_px <= 0 or len(polys) < 2:
        return polys
    polys = [p.copy() for p in polys]
    for _ in range(len(polys)):
        done = True
        for i, pa, da in _endpoints(polys):
            best = None
            for j, q in enumerate(polys):
                if j == i or len(q) < 2:
                    continue
                a, b = q[:-1], q[1:]
                ab = b - a
                L2 = (ab ** 2).sum(1)
                t = np.clip(((pa - a) * ab).sum(1) / np.maximum(L2, 1e-9), 0, 1)
                proj = a + t[:, None] * ab
                d = np.hypot(*(proj - pa).T)
                k = int(d.argmin())
                if d[k] == 0 or d[k] > gap_px or (best and d[k] >= best[0]):
                    continue
                v = (proj[k] - pa) / d[k]
                if np.dot(v, da) < 0.5:
                    continue
                best = (d[k], j, k, proj[k])
            if best is None:
                continue
            _, j, k, x = best
            q = polys[j]
            polys[j] = np.vstack([q[:k + 1], x[None]])
            polys.append(np.vstack([x[None], q[k + 1:]]))
            polys.append(np.stack([pa, x]))
            done = False
            break  # endpoints changed; recompute
        if done:
            break
    return [p for p in polys if len(p) >= 2 and _length(p) > 0]


def _extend_to_edge(polys, size_xy, edge_px):
    if edge_px <= 0:
        return polys
    w, h = size_xy
    out = [p.copy() for p in polys]
    for i, p, d in _endpoints(polys):
        x, y = p
        cand = []
        if x < edge_px: cand.append(np.array([0.0, y]))
        if w - x < edge_px: cand.append(np.array([w, y]))
        if y < edge_px: cand.append(np.array([x, 0.0]))
        if h - y < edge_px: cand.append(np.array([x, h]))
        if not cand:
            continue
        q = min(cand, key=lambda c: np.linalg.norm(c - p))
        if np.allclose(q, p):
            continue
        out.append(np.stack([p, q]))
    return out


def prob_to_lines(prob: np.ndarray, tile_w: int, tile_h: int, mpp: float, cfg: PostCfg) -> list[np.ndarray]:
    """prob: HxW map at model resolution. Returns polylines in original tile pixel coords (x, y)."""
    H, W = prob.shape
    sx, sy = tile_w / W, tile_h / H             # model px -> tile px
    m_per_model_px = mpp * sx
    mask = prob > cfg.thr
    if 0 < cfg.thr_low < cfg.thr:
        lab, n = ndimage.label(prob > cfg.thr_low, structure=np.ones((3, 3)))
        keep = np.zeros(n + 1, bool); keep[np.unique(lab[mask])] = True; keep[0] = False
        mask = keep[lab]
    mask = ndimage.binary_closing(mask, structure=np.ones((3, 3)))
    min_area = int(cfg.min_area_m2 / (m_per_model_px ** 2))
    if min_area > 1:
        mask = remove_small_objects(mask, min_size=min_area)
    if not mask.any():
        return []
    skel = skeletonize(mask)
    paths, _ = _trace(skel)
    # model pixel centre (c + 0.5) -> continuous tile coords, (0, 0) = top-left corner
    polys = [np.array([((c + 0.5) * sx, (r + 0.5) * sy) for r, c in p], np.float64) for p in paths if len(p) > 1]
    to_px = 1.0 / mpp  # metres -> tile px
    polys = _prune(polys, cfg.spur_m * to_px, cfg.min_len_m * to_px)
    polys = _bridge(polys, cfg.gap_m * to_px)
    polys = _snap_tjunctions(polys, cfg.tjunc_m * to_px)
    polys = _extend_to_edge(polys, (tile_w, tile_h), cfg.edge_m * to_px)
    out = []
    for p in polys:
        if cfg.simplify_px > 0 and len(p) > 2:
            ls = LineString(p).simplify(cfg.simplify_px, preserve_topology=False)
            p = np.asarray(ls.coords)
        p[:, 0] = p[:, 0].clip(0, tile_w)
        p[:, 1] = p[:, 1].clip(0, tile_h)
        if len(p) >= 2 and _length(p) > 0:
            out.append(p)
    # the scorer accepts at most MAX_VERTICES per tile: keep the longest lines first
    if sum(len(p) for p in out) > MAX_VERTICES:
        kept, left = [], MAX_VERTICES
        for p in sorted(out, key=_length, reverse=True):
            if len(p) <= left:
                kept.append(p); left -= len(p)
        out = kept
    return out
