"""Target-shaped features from estimated human state and exact robot telemetry.

Mirrors the label definition in DataDescription.md: the robot holds its heading (future yaw is zero)
at forward = reference speed, slow = 0.35 x reference, stop = 0, after one tick of the pending
command; an event is human clearance below 0.20 m (root distance minus 0.55 m) or a prop contact,
accumulated up to 1/2/3 s and cut off at goal arrival (0.25 m). The human is extrapolated at constant
velocity (and, separately, held still) from positions estimated over the nine observed frames.
"""
from __future__ import annotations

import numpy as np

DT = 0.1
HORIZONS = (1.0, 2.0, 3.0)
ACTIONS = (("forward", 1.0), ("slow", 0.35), ("stop", 0.0))
STEPS = int(round(HORIZONS[-1] / DT))
T_OBS = np.arange(-8, 1) * DT


def _names():
    n = ["vis_frames", "vis_last", "vis_patches_last", "h_dist_now", "h_fwd_now", "h_side_now",
         "h_vx", "h_vz", "h_speed", "h_v_fwd", "h_v_side", "h_fit_resid", "goal_dist", "goal_fwd", "goal_side",
         "ref_speed", "pending_v", "pending_w", "ahead_clear", "ahead_clear_wide",
         "h_moved", "h_speed9", "h_v9_fwd", "h_v9_side"]
    for mode in ("cv", "still"):
        for a, _ in ACTIONS:
            for h in HORIZONS:
                n.append(f"min_dist_{mode}_{a}_{int(h)}s")
            n.append(f"t_min_{mode}_{a}")
    for a, _ in ACTIONS:
        n.append(f"t_goal_{a}")
    return tuple(n)


FEATURE_NAMES = _names()


def robot_frame(tel_last: np.ndarray):
    """Robot ground position (x, z) and unit forward/side vectors in episode x/z."""
    p = np.array([tel_last[0], tel_last[2]], np.float64)
    yaw = float(tel_last[3])
    fwd = np.array([np.cos(yaw), -np.sin(yaw)])
    side = np.array([-fwd[1], fwd[0]])
    return p, fwd, side


def human_velocity(pos: np.ndarray, weights: np.ndarray | None = None, last_k: int = 6,
                   outlier_m: float = 0.35, still_speed: float = 0.15):
    """Robust weighted constant-velocity fit over the last visible frames.

    Frames are weighted by detection support; frames further than `outlier_m` from a first fit are
    dropped and the fit repeated. Speeds below `still_speed` (within estimate noise) are set to zero.
    Returns (position at t=0, velocity, rms residual).
    """
    ok = np.isfinite(pos[:, 0])
    idx = np.flatnonzero(ok)
    if len(idx) == 0:
        return None, None, np.nan
    idx = idx[-last_k:]
    w = np.ones(len(idx)) if weights is None else np.asarray(weights, float)[idx]
    if len(idx) < 3 or np.ptp(T_OBS[idx]) < 0.25:
        p_now = np.average(pos[idx].astype(np.float64), axis=0, weights=w)
        return p_now, np.zeros(2), np.nan

    def fit(sel):
        t = T_OBS[idx][sel]
        A = np.stack([np.ones_like(t), t], 1) * np.sqrt(w[sel])[:, None]
        b = pos[idx][sel].astype(np.float64) * np.sqrt(w[sel])[:, None]
        coef, *_ = np.linalg.lstsq(A, b, rcond=None)
        return coef

    sel = np.ones(len(idx), bool)
    coef = fit(sel)
    res = np.hypot(*(pos[idx] - (coef[0] + np.outer(T_OBS[idx], coef[1]))).T)
    if (res > outlier_m).any() and (res <= outlier_m).sum() >= 3:
        sel = res <= outlier_m
        coef = fit(sel)
        res = np.hypot(*(pos[idx] - (coef[0] + np.outer(T_OBS[idx], coef[1]))).T)
    p_now, v = coef[0], coef[1]
    if np.hypot(*v) < still_speed:
        p_now = np.average(pos[idx][sel].astype(np.float64), axis=0, weights=w[sel])
        v = np.zeros(2)
    return p_now, v, float(np.sqrt(np.mean(res[sel] ** 2)))


def ahead_clearance(points_last: np.ndarray, human_prob_last: np.ndarray | None, p: np.ndarray, fwd, side,
                    half_width: float) -> float:
    """Forward distance to the nearest non-human obstacle point (height 0.05-1.2 m) in the robot corridor."""
    P = points_last.reshape(-1, 3)
    ok = np.isfinite(P[:, 0]) & (P[:, 1] > 0.05) & (P[:, 1] < 1.2)
    if human_prob_last is not None:
        ok &= human_prob_last.reshape(-1) < 0.5
    rel = P[ok][:, [0, 2]] - p
    f, s = rel @ fwd, rel @ side
    sel = (f > 0) & (np.abs(s) < half_width)
    return float(f[sel].min()) if sel.any() else 8.0


def episode_features(z, pos_est: np.ndarray, counts: np.ndarray, points_last: np.ndarray | None = None,
                     human_prob_last: np.ndarray | None = None) -> np.ndarray:
    tel = z["telemetry"].astype(np.float64)
    tl = tel[-1]
    p, fwd, side = robot_frame(tl)
    ref, pend = float(tl[5]), float(tl[4])
    goal_fwd, goal_side = float(tl[6]), float(tl[8])
    goal_dist = float(np.hypot(goal_fwd, goal_side))
    wts = np.clip(np.asarray(counts, float) / 100.0, 0.05, 1.0)
    h_now, h_v, resid = human_velocity(pos_est, wts)
    _, h_v9, _ = human_velocity(pos_est, wts, last_k=9)
    vis = np.flatnonzero(np.isfinite(pos_est[:, 0]))
    moved = float(np.hypot(*(pos_est[vis[-1]] - pos_est[vis[0]]))) if len(vis) >= 2 else np.nan
    out = {
        "vis_frames": float(np.isfinite(pos_est[:, 0]).sum()), "vis_last": float(np.isfinite(pos_est[-1, 0])),
        "vis_patches_last": float(counts[-1]), "h_fit_resid": resid, "goal_dist": goal_dist,
        "goal_fwd": goal_fwd, "goal_side": goal_side, "ref_speed": ref, "pending_v": pend,
        "pending_w": float(z["angular_velocity"][-1]), "h_moved": moved,
        "h_speed9": float(np.hypot(*h_v9)) if h_v9 is not None else np.nan,
        "h_v9_fwd": float(h_v9 @ fwd) if h_v9 is not None else np.nan,
        "h_v9_side": float(h_v9 @ side) if h_v9 is not None else np.nan,
    }
    if points_last is not None:
        out["ahead_clear"] = ahead_clearance(points_last, human_prob_last, p, fwd, side, 0.35)
        out["ahead_clear_wide"] = ahead_clearance(points_last, human_prob_last, p, fwd, side, 0.6)
    t_future = np.arange(1, STEPS + 1) * DT
    for a, mult in ACTIONS:
        v = ref * mult
        # one tick at the pending command, then the new speed; time to reach within 0.25 m of the goal
        travel = pend * DT + v * np.maximum(t_future - DT, 0)
        reach = goal_fwd - 0.25
        hit = np.flatnonzero(travel >= reach) if goal_fwd > 0 else np.array([], int)
        out[f"t_goal_{a}"] = float(t_future[hit[0]]) if len(hit) else 99.0
        robot = p + np.outer(travel, fwd)
        active = np.ones(STEPS, bool)
        if len(hit):
            active[hit[0] + 1:] = False
        for mode in ("cv", "still"):
            if h_now is None:
                continue
            vel = h_v if mode == "cv" else np.zeros(2)
            human = h_now + np.outer(t_future, vel)
            d = np.hypot(*(human - robot).T)
            d = np.where(active, d, np.inf)
            for hzn in HORIZONS:
                k = int(round(hzn / DT))
                out[f"min_dist_{mode}_{a}_{int(hzn)}s"] = float(d[:k].min()) if np.isfinite(d[:k]).any() else 99.0
            out[f"t_min_{mode}_{a}"] = float(t_future[int(np.argmin(d))]) if np.isfinite(d).any() else 99.0
    if h_now is not None:
        rel = h_now - p
        out.update({"h_dist_now": float(np.hypot(*rel)), "h_fwd_now": float(rel @ fwd), "h_side_now": float(rel @ side),
                    "h_vx": float(h_v[0]), "h_vz": float(h_v[1]), "h_speed": float(np.hypot(*h_v)),
                    "h_v_fwd": float(h_v @ fwd), "h_v_side": float(h_v @ side)})
    return np.array([out.get(n, np.nan) for n in FEATURE_NAMES], np.float32)
