"""Human-intent features relative to the robot's straight-ahead path, from estimated positions only.

Complements risk_features (closest approach under extrapolation) with the geometry of a crossing:
when and where the person reaches the robot's path line, and, per action, whether the robot would be
there before or after them. Also captures approach/recession, heading and start/stop behaviour by
comparing early and late velocity within the nine observed frames.
"""
from __future__ import annotations

import numpy as np

from competition import risk_features as rf

NO_CROSS = 99.0


def _names():
    n = ["rel_fwd", "rel_side_abs", "radial_speed", "heading_cos", "heading_sin", "v_side_toward",
         "t_cross", "f_cross", "v_early", "v_late", "dv_fwd", "dv_side", "started", "stopped"]
    for a, _ in rf.ACTIONS:
        n += [f"gap_{a}", f"gap_abs_{a}", f"robot_at_cross_{a}"]
    return tuple(n)


FEATURE_NAMES = _names()


def _window_velocity(pos, weights, frames):
    p = np.full_like(pos, np.nan)
    p[frames] = pos[frames]
    _, v, _ = rf.human_velocity(p, weights, last_k=len(frames), still_speed=0.0)
    return v


def episode_intent(tel: np.ndarray, pos: np.ndarray, counts: np.ndarray) -> np.ndarray:
    out = dict.fromkeys(FEATURE_NAMES, np.nan)
    p, fwd, side = rf.robot_frame(tel[-1])
    ref, pend = float(tel[-1][5]), float(tel[-1][4])
    w = np.clip(np.asarray(counts, float) / 100.0, 0.05, 1.0)
    h_now, v, _ = rf.human_velocity(pos, w)
    if h_now is None:
        return np.array([out[k] for k in FEATURE_NAMES], np.float32)
    rel = h_now - p
    f0, s0 = float(rel @ fwd), float(rel @ side)
    vf, vs = float(v @ fwd), float(v @ side)
    dist = max(float(np.hypot(f0, s0)), 1e-6)
    v_rel = v - pend * fwd
    speed = float(np.hypot(*v))
    out.update(rel_fwd=f0, rel_side_abs=abs(s0), radial_speed=float(rel @ v_rel) / dist,
               heading_cos=vf / speed if speed > 0 else 0.0, heading_sin=vs / speed if speed > 0 else 0.0,
               v_side_toward=-np.sign(s0) * vs)
    # crossing of the robot's path line (side = 0)
    t_cross = -s0 / vs if abs(vs) > 0.05 and -s0 / vs > 0 else NO_CROSS
    f_cross = f0 + vf * t_cross if t_cross < NO_CROSS else NO_CROSS
    out.update(t_cross=min(t_cross, NO_CROSS), f_cross=f_cross)
    for a, mult in rf.ACTIONS:
        if t_cross < NO_CROSS:
            travel = pend * rf.DT + ref * mult * max(t_cross - rf.DT, 0.0)
            gap = f_cross - travel          # > 0: person crosses ahead of where the robot will be
            out.update({f"gap_{a}": gap, f"gap_abs_{a}": abs(gap), f"robot_at_cross_{a}": travel})
        else:
            out.update({f"gap_{a}": NO_CROSS, f"gap_abs_{a}": NO_CROSS, f"robot_at_cross_{a}": NO_CROSS})
    # start/stop behaviour: early (frames 0-4) vs late (frames 4-8) velocity
    ve = _window_velocity(pos, w, np.arange(0, 5))
    vl = _window_velocity(pos, w, np.arange(4, 9))
    if ve is not None and vl is not None:
        se, sl = float(np.hypot(*ve)), float(np.hypot(*vl))
        out.update(v_early=se, v_late=sl, dv_fwd=float((vl - ve) @ fwd), dv_side=float((vl - ve) @ side),
                   started=float(se < 0.15 <= sl), stopped=float(sl < 0.15 <= se))
    return np.array([out[k] for k in FEATURE_NAMES], np.float32)
