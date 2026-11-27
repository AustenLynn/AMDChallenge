"""Refine OOF human position estimates: per-fold ray-offset correction and visibility gating.

Reads the OOF patch probabilities from competition.human_detector_cv, recomputes geometry from the
permitted inputs, learns the surface-to-root ray offset on the *training* folds only (median along-ray
residual on well-visible frames), and re-estimates positions for each held-out fold. Reports position
and velocity error against the training-only annotations, and writes a file with the same keys so
competition.cv_human_model can consume it.

  python -m competition.refine_human --data data/reference/generated --folds artifacts/reference_folds.csv \
      --human data/cache/human_reference/oof_human.npz --output data/cache/human_reference/oof_human_refined.npz
"""
from __future__ import annotations

import argparse
import os
import csv
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from competition import human_state as hs
from competition.human_detector_cv import load_prob
from competition import risk_features as rf

MIN_PATCHES = 20
WELL_VISIBLE = 100


def true_velocity(pt: np.ndarray) -> np.ndarray:
    t = rf.T_OBS[-6:]
    A = np.stack([np.ones_like(t), t], 1)
    return np.linalg.lstsq(A, pt[-6:].astype(np.float64), rcond=None)[0][1]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--folds", required=True, type=Path)
    ap.add_argument("--human", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    args = ap.parse_args(argv)

    z = np.load(args.human)
    ids, prob, pos_true, old_est = z["ids"].tolist(), load_prob(args.human, z), z["pos_true"], z["pos_est"]
    prob_ref = os.path.relpath(Path(args.human).parent / str(z["prob_file"]), Path(args.output).parent) \
        if "prob_file" in z.files else None
    with open(args.folds, newline="") as fh:
        folds = {r["ID"]: int(r["fold"]) for r in csv.DictReader(fh)}
    fold = np.array([folds[i] for i in ids])

    # Single streaming pass: per-frame raw median, ray directions and shape descriptors.
    # Only these compact arrays are kept; geometry is recomputed per episode and discarded.
    nE = len(ids)
    D = np.full((nE, 9, len(hs.FRAME_DESCRIPTORS)), np.nan, np.float32)
    MED = np.full((nE, 9, 2), np.nan); RN = np.full((nE, 9, 2), np.nan); AN = np.full((nE, 9, 2), np.nan)
    counts = np.zeros((nE, 9), np.int32)
    for e, i in enumerate(ids):
        with np.load(args.data / "inputs" / f"{i}.npz") as z_e:
            _, g = hs.episode_patch_features(z_e)
        pe = prob[e].astype(np.float32)
        _, counts[e] = hs.estimate_positions(pe, g, min_patches=MIN_PATCHES)
        for f in range(9):
            if counts[e, f] < MIN_PATCHES:
                continue
            r = hs.frame_descriptor(pe[f], g["points"][f], g["camera"][f], f)
            if r is not None:
                D[e, f], MED[e, f], RN[e, f], AN[e, f] = r
        if (e + 1) % 1000 == 0:
            print(f"descriptors {e + 1}/{nE}", flush=True)

    # Fixed ray offset (median along-ray residual on well-visible training-fold frames).
    along = ((pos_true - MED) * RN).sum(-1)
    est = np.full_like(old_est, np.nan)
    offsets = {}
    for k in sorted(set(fold.tolist())):
        tr = (fold != k)[:, None] & np.isfinite(along) & (counts >= WELL_VISIBLE)
        off = float(np.median(along[tr]))
        offsets[str(k)] = off
        va = fold == k
        est[va] = MED[va] + off * RN[va]

    # Learned per-frame correction in ray coordinates (fit on training folds, applied to held-out fold).
    has = np.isfinite(D[..., 0])
    tgt_along = ((pos_true - MED) * RN).sum(-1)
    tgt_across = ((pos_true - MED) * AN).sum(-1)
    learned = np.full_like(est, np.nan)
    for k in sorted(set(fold.tolist())):
        trm = (fold != k)[:, None] & has & np.isfinite(tgt_along)
        vam = (fold == k)[:, None] & has
        preds = []
        for tgt in (tgt_along, tgt_across):
            m = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, loss="absolute_error",
                                              random_state=41).fit(D[trm], tgt[trm])
            preds.append(m.predict(D[vam]))
        learned[vam] = MED[vam] + preds[0][:, None] * RN[vam] + preds[1][:, None] * AN[vam]
    fixed = est
    est = learned

    def pos_err(p):
        ok = np.isfinite(p[..., 0]) & np.isfinite(pos_true[..., 0])
        err = np.hypot(*(p - pos_true).transpose(2, 0, 1))[ok]
        return {q: round(float(np.quantile(err, v)), 4) for q, v in (("median", .5), ("p75", .75), ("p90", .9), ("p95", .95))} | {"frames": int(ok.sum())}

    def vel_err(p, robust: bool):
        errs, still_ok = [], []
        for e in range(len(ids)):
            if robust:
                _, v, _ = rf.human_velocity(p[e], np.clip(counts[e] / 100.0, 0.05, 1.0))
            else:
                ok = np.flatnonzero(np.isfinite(p[e][:, 0]))[-6:]
                if len(ok) < 3:
                    v = None
                else:
                    t = rf.T_OBS[ok]
                    v = np.linalg.lstsq(np.stack([np.ones_like(t), t], 1), p[e][ok].astype(float), rcond=None)[0][1]
            if v is None:
                continue
            vt = true_velocity(pos_true[e])
            errs.append(np.hypot(*(v - vt)))
            still_ok.append((np.hypot(*v) < 0.15) == (np.hypot(*vt) < 0.15))
        errs = np.array(errs)
        return {"median": round(float(np.median(errs)), 4), "p90": round(float(np.quantile(errs, .9)), 4),
                "still_vs_moving_agreement": round(float(np.mean(still_ok)), 4), "episodes": len(errs)}

    report = {
        "ray_offset_by_fold": offsets,
        "position_error_m": {"before": pos_err(old_est), "fixed_offset": pos_err(fixed), "learned": pos_err(est)},
        "velocity_error_mps": {"before_plain_fit": vel_err(old_est, False), "fixed_offset_robust": vel_err(fixed, True),
                               "learned_robust": vel_err(est, True)},
    }
    extra = {"prob_file": np.array(prob_ref)} if prob_ref else {"prob": np.asarray(prob)}
    np.savez_compressed(args.output, ids=np.array(ids), pos_est=est, counts=counts, pos_true=pos_true,
                        D=D, MED=MED, RN=RN, AN=AN, **extra)
    print(json.dumps(report, indent=2))
    (args.output.with_suffix(".json")).write_text(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
