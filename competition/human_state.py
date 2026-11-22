"""Human-state perception from inference-permitted arrays only (rgb, depth, intrinsics, camera_to_episode).

Per frame, the image is reduced to a 48 x 64 grid of 4 x 4 patches. Each patch gets appearance,
geometry and multi-frame motion features. A classifier trained on the training-only `human_mask`
annotation predicts which patches show the person; their back-projected points give an estimate of
the person's ground position per frame. Annotations are used as training labels only, never as inputs.
"""
from __future__ import annotations

import numpy as np

H, W, S = 192, 256, 4            # image size and patch stride
GH, GW = H // S, W // S          # 48 x 64 patch grid
DEPTH_MIN, DEPTH_MAX = 0.03, 8.0

PATCH_FEATURES = (
    "r", "g", "b", "r_std", "g_std", "b_std",
    "depth_med", "depth_min", "depth_max", "height", "height_min", "height_max",
    "ground_dist", "row", "col", "frame",
    "bg_residual", "bg_residual_min", "n_views", "depth_rel_row",
)


def patch_view(a: np.ndarray) -> np.ndarray:
    """(9, H, W, ...) -> (9, GH, GW, S*S, ...)"""
    f = a.shape[0]
    rest = a.shape[3:]
    return a.reshape(f, GH, S, GW, S, *rest).swapaxes(2, 3).reshape(f, GH, GW, S * S, *rest)


def patch_centres(K: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    v, u = np.meshgrid(np.arange(GH) * S + (S - 1) / 2, np.arange(GW) * S + (S - 1) / 2, indexing="ij")
    return u, v


def backproject(depth: np.ndarray, u: np.ndarray, v: np.ndarray, K: np.ndarray, T: np.ndarray) -> np.ndarray:
    """Camera pixels with optical-axis depth -> episode-frame points, shape (..., 3)."""
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    P = np.stack([(u - cx) * depth / fx, -(v - cy) * depth / fy, -depth, np.ones_like(depth)], -1)
    return (P @ T.T)[..., :3]


def project(points: np.ndarray, K: np.ndarray, T: np.ndarray):
    """Episode-frame points -> (u, v, depth) in the camera with camera_to_episode T."""
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    Ph = np.concatenate([points, np.ones(points.shape[:-1] + (1,))], -1)
    C = Ph @ np.linalg.inv(T).T
    d = -C[..., 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        return C[..., 0] * fx / d + cx, -C[..., 1] * fy / d + cy, d


def background_depth(dmed: np.ndarray, K: np.ndarray, T: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For each frame t and patch: depth that the other frames see along that ray (z-buffered splat).

    Returns (max over other frames, min over other frames, number of frames that saw it). A person
    standing in front of static background in frame t shows up as max_other - depth_t > 0 when the
    person (or the camera) has moved between frames.
    """
    u, v = patch_centres(K)
    nf = dmed.shape[0]
    pts = [backproject(dmed[s], u, v, K, T[s]) for s in range(nf)]
    valid = (dmed > DEPTH_MIN) & (dmed < DEPTH_MAX)
    seen = np.full((nf, nf, GH, GW), np.nan, np.float32)
    for t in range(nf):
        for s in range(nf):
            if s == t:
                continue
            pu, pv, pd = project(pts[s][valid[s]], K, T[t])
            gi, gj = np.floor(pv / S).astype(int), np.floor(pu / S).astype(int)
            ok = (pd > DEPTH_MIN) & (gi >= 0) & (gi < GH) & (gj >= 0) & (gj < GW)
            buf = np.full(GH * GW, np.inf)
            np.minimum.at(buf, gi[ok] * GW + gj[ok], pd[ok])
            buf[np.isinf(buf)] = np.nan
            seen[t, s] = buf.reshape(GH, GW)
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return np.nanmax(seen, 1), np.nanmin(seen, 1), np.isfinite(seen).sum(1)


def episode_patch_features(z) -> tuple[np.ndarray, dict]:
    """All patch features for one episode: array (9, GH, GW, F) plus geometry for later steps."""
    K, T = z["intrinsics"].astype(np.float64), z["camera_to_episode"].astype(np.float64)
    depth = z["depth"].astype(np.float32)
    rgb = z["rgb"].astype(np.float32) / 255.0
    dp = patch_view(depth)
    dmed = np.median(dp, -1)
    cp = patch_view(rgb)
    u, v = patch_centres(K)
    pts = np.stack([backproject(dmed[f], u, v, K, T[f]) for f in range(9)])  # (9, GH, GW, 3)
    # height range inside each patch from its min/max depth rows is approximated by the patch extremes
    pmin = np.stack([backproject(dp[f].min(-1), u, v, K, T[f]) for f in range(9)])
    pmax = np.stack([backproject(dp[f].max(-1), u, v, K, T[f]) for f in range(9)])
    cam = T[:, :3, 3]
    ground = np.hypot(pts[..., 0] - cam[:, None, None, 0], pts[..., 2] - cam[:, None, None, 2])
    bg_max, bg_min, n_views = background_depth(dmed, K, T)
    rows = np.broadcast_to(np.arange(GH)[None, :, None], dmed.shape)
    cols = np.broadcast_to(np.arange(GW)[None, None, :], dmed.shape)
    frames = np.broadcast_to(np.arange(9)[:, None, None], dmed.shape)
    row_med = np.median(dmed, axis=2, keepdims=True)
    feats = np.stack([
        *np.moveaxis(cp.mean(-2), -1, 0), *np.moveaxis(cp.std(-2), -1, 0),
        dmed, dp.min(-1), dp.max(-1), pts[..., 1],
        np.minimum(pmin[..., 1], pmax[..., 1]), np.maximum(pmin[..., 1], pmax[..., 1]),
        ground, rows, cols, frames,
        bg_max - dmed, bg_min - dmed, n_views, dmed - row_med,
    ], -1).astype(np.float32)
    feats[~np.isfinite(feats)] = np.nan
    return feats, {"points": pts, "depth": dmed, "camera": cam, "T": T, "K": K}


def patch_labels(mask: np.ndarray) -> np.ndarray:
    """Fraction of human pixels per patch, (9, GH, GW)."""
    return patch_view(mask.astype(np.float32)).mean(-1)


def estimate_positions(prob: np.ndarray, geom: dict, threshold: float = 0.5, min_patches: int = 3,
                       ray_offset: float = 0.0):
    """Per-frame human ground position (x, z) from patches with prob > threshold.

    The median of the visible surface lies in front of the body root, so the estimate is pushed
    `ray_offset` metres further along the ground-plane camera ray (fit on training folds only).
    Returns positions (9, 2) with NaN where fewer than `min_patches` patches are detected, plus the
    detected patch counts (9,).
    """
    pos = np.full((9, 2), np.nan, np.float32)
    count = np.zeros(9, np.int32)
    cam = geom.get("camera")
    for f in range(9):
        sel = (prob[f] > threshold) & np.isfinite(geom["points"][f][..., 0])
        count[f] = sel.sum()
        if count[f] >= min_patches:
            p = geom["points"][f][sel]
            est = np.array([np.median(p[:, 0]), np.median(p[:, 2])])
            if ray_offset and cam is not None:
                ray = est - cam[f][[0, 2]]
                n = np.linalg.norm(ray)
                if n > 1e-6:
                    est = est + ray_offset * ray / n
            pos[f] = est
    return pos, count


FRAME_DESCRIPTORS = (
    "count", "mean_prob", "dist", "col_mean_frac", "along_p10", "along_p50", "along_p90", "across_p10", "across_p90",
    "height_p50", "height_p90", "row_min", "row_max", "col_min", "col_max", "touches_edge", "frame",
)


def frame_descriptor(prob_f: np.ndarray, points_f: np.ndarray, cam_f: np.ndarray, frame: int,
                     threshold: float = 0.5):
    """Shape statistics of the detected region in ray coordinates, plus the raw median estimate.

    Returns (descriptor vector, median xz, unit ray direction, unit across direction) or None when
    nothing is detected. Used to learn the surface-to-root correction per frame.
    """
    sel = (prob_f > threshold) & np.isfinite(points_f[..., 0])
    if sel.sum() < 3:
        return None
    p = points_f[sel]
    med = np.array([np.median(p[:, 0]), np.median(p[:, 2])])
    ray = med - cam_f[[0, 2]]
    dist = float(np.linalg.norm(ray))
    rn = ray / max(dist, 1e-6)
    an = np.array([-rn[1], rn[0]])
    rel = p[:, [0, 2]] - med
    along, across = rel @ rn, rel @ an
    rows, cols = np.nonzero(sel)
    d = np.array([
        sel.sum(), float(prob_f[sel].mean()), dist, float(cols.mean() / GW),
        *np.quantile(along, [.1, .5, .9]), *np.quantile(across, [.1, .9]),
        *np.quantile(p[:, 1], [.5, .9]), rows.min(), rows.max(), cols.min(), cols.max(),
        float(rows.min() == 0 or cols.min() == 0 or rows.max() == GH - 1 or cols.max() == GW - 1), frame,
    ], np.float32)
    return d, med, rn, an
