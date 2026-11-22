"""Out-of-fold human patch detector and position estimates on a generated dataset.

Trains a HistGradientBoosting patch classifier per fold on the training-only human_mask labels and
predicts the held-out episodes, so every episode's probabilities come from a model that never saw it.
Writes OOF patch probabilities and per-frame position estimates, and reports detection and position
error against the training-only annotations.

  python -m competition.human_detector_cv --data data/reference/generated \
      --folds artifacts/reference_folds.csv --output data/cache/human_reference
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score

from competition import human_state as hs

NEG_RATE = 0.04
SEED = 41


def load(data: Path, ids: list[str]):
    n = len(ids)
    X = np.empty((n, 9, hs.GH, hs.GW, len(hs.PATCH_FEATURES)), np.float16)
    Y = np.empty((n, 9, hs.GH, hs.GW), np.float16)
    pos_true = np.full((n, 9, 2), np.nan, np.float32)
    geoms = []
    t = time.time()
    for k, i in enumerate(ids):
        with np.load(data / "inputs" / f"{i}.npz") as z:
            f, g = hs.episode_patch_features(z)
        with np.load(data / "annotations" / f"{i}.npz") as a:
            Y[k] = hs.patch_labels(a["human_mask"])
            pos_true[k] = a["human_position_episode"][:, [0, 2]]
        X[k] = f
        geoms.append({"points": g["points"].astype(np.float32)})
        if (k + 1) % 200 == 0:
            print(f"features {k + 1}/{n} ({time.time() - t:.0f}s)", flush=True)
    return X, Y, pos_true, geoms


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, type=Path, help="generated/ folder with Train.csv, inputs/, annotations/")
    ap.add_argument("--folds", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    args = ap.parse_args(argv)

    with open(args.data / "Train.csv", newline="") as fh:
        ids = [r["ID"] for r in csv.DictReader(fh)]
    with open(args.folds, newline="") as fh:
        folds = {r["ID"]: int(r["fold"]) for r in csv.DictReader(fh)}
    missing = [i for i in ids if i not in folds]
    if missing:
        print(f"error: {len(missing)} IDs without folds (e.g. {missing[:3]})", file=sys.stderr)
        return 1
    fold = np.array([folds[i] for i in ids])

    X, Y, pos_true, geoms = load(args.data, ids)
    F = X.shape[-1]
    prob = np.zeros(Y.shape, np.float16)
    rng = np.random.default_rng(SEED)
    per_fold = {}
    for k in sorted(set(fold.tolist())):
        tr = np.flatnonzero(fold != k)
        Xtr = X[tr].reshape(-1, F)
        ytr = (Y[tr].reshape(-1) > 0.5)
        keep = ytr | (rng.random(len(ytr)) < NEG_RATE)
        w = np.where(ytr[keep], 1.0, 1.0 / NEG_RATE)  # undo negative subsampling in the loss
        clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1, max_leaf_nodes=63,
                                             l2_regularization=1.0, random_state=SEED)
        t = time.time()
        clf.fit(Xtr[keep].astype(np.float32), ytr[keep], sample_weight=w)
        va = np.flatnonzero(fold == k)
        p = clf.predict_proba(X[va].reshape(-1, F).astype(np.float32))[:, 1]
        prob[va] = p.reshape(len(va), 9, hs.GH, hs.GW)
        ap_k = average_precision_score(Y[va].reshape(-1) > 0.5, p)
        per_fold[str(k)] = {"train_patches": int(keep.sum()), "positives": int(ytr.sum()), "patch_AP": float(ap_k),
                            "fit_seconds": round(time.time() - t, 1)}
        print(f"fold {k}: AP={ap_k:.4f} fit {time.time() - t:.0f}s", flush=True)

    # Evaluation against training-only annotations.
    lab = Y > 0.5
    pred = prob > 0.5
    inter = (lab & pred).sum((2, 3))
    union = (lab | pred).sum((2, 3))
    visible = lab.sum((2, 3)) >= 3
    pos_est = np.full_like(pos_true, np.nan)
    counts = np.zeros(pos_true.shape[:2], np.int32)
    for e in range(len(ids)):
        pos_est[e], counts[e] = hs.estimate_positions(prob[e].astype(np.float32), geoms[e])
    detected = np.isfinite(pos_est[..., 0])
    err = np.hypot(*(pos_est - pos_true).transpose(2, 0, 1))
    both = visible & detected
    metrics = {
        "episodes": len(ids), "per_fold": per_fold,
        "patch_AP_overall": float(average_precision_score(lab.reshape(-1), prob.reshape(-1).astype(np.float32))),
        "frame_IoU_mean_visible": float((inter[visible] / np.maximum(union[visible], 1)).mean()),
        "frames_visible": int(visible.sum()), "frames_total": int(visible.size),
        "detection_recall": float((detected & visible).sum() / max(visible.sum(), 1)),
        "false_detection_rate": float((detected & ~visible).sum() / max((~visible).sum(), 1)),
        "position_error_m": {q: float(np.nanquantile(err[both], v)) for q, v in
                             (("median", .5), ("p75", .75), ("p90", .9), ("p95", .95))},
        "position_bias_m": {"x": float(np.nanmean((pos_est - pos_true)[both][:, 0])),
                            "z": float(np.nanmean((pos_est - pos_true)[both][:, 1]))},
    }
    args.output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output / "oof_human.npz", ids=np.array(ids), prob=prob, pos_est=pos_est,
                        counts=counts, pos_true=pos_true)
    (args.output / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps({k: v for k, v in metrics.items() if k != "per_fold"}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
