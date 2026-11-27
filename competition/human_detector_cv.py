"""Out-of-fold human patch detector and position estimates on a generated dataset (streaming).

Trains a HistGradientBoosting patch classifier per fold on the training-only human_mask labels and
predicts the held-out episodes, so every episode's probabilities come from a model that never saw it.
Writes OOF patch probabilities and per-frame position estimates, and reports detection and position
error against the training-only annotations.

Memory stays bounded as the dataset grows: pass 1 keeps only a training sample of patches (all human
patches at POS_RATE plus background at NEG_RATE, drawn with a per-episode seed); pass 2 recomputes
features episode by episode for prediction. Probabilities go to a memory-mapped float16 file
(oof_prob.npy, ~55 KB/episode on disk), so RAM does not grow with the number of episodes.

  python -m competition.human_detector_cv --data data/reference/generated \
      --folds artifacts/reference_folds.csv --output data/cache/human_reference
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score

from competition import human_state as hs

NEG_RATE = 0.04
POS_RATE = 1.0
SEED = 41


def episode_rng(episode_id: str) -> np.random.Generator:
    """Sampling stream that depends only on the episode, not on file order or fold."""
    return np.random.default_rng(int.from_bytes(hashlib.sha256(f"{SEED}/{episode_id}".encode()).digest()[:8], "big"))


def load_prob(npz_path: Path, z) -> np.ndarray:
    """Patch probabilities for an OOF/refined npz: inline array (older files) or memory-mapped sidecar."""
    if "prob" in z.files:
        return z["prob"]
    return np.load(Path(npz_path).parent / str(z["prob_file"]), mmap_mode="r")


def episode_arrays(data: Path, episode_id: str):
    with np.load(data / "inputs" / f"{episode_id}.npz") as z:
        feats, geom = hs.episode_patch_features(z)
    with np.load(data / "annotations" / f"{episode_id}.npz") as a:
        labels = hs.patch_labels(a["human_mask"])
        pos_true = a["human_position_episode"][:, [0, 2]].astype(np.float32)
    return feats, labels, pos_true, geom


def in_train_subset(episode_id: str, fraction: float) -> bool:
    """Deterministic, order-independent episode subset for detector training (bounds memory on big data)."""
    if fraction >= 1.0:
        return True
    return episode_rng(episode_id + "/subset").random() < fraction


def sample_training_rows(data: Path, ids: list[str], neg_rate: float, pos_rate: float, train_fraction: float = 1.0):
    """Pass 1: per-episode feature sample. Returns X (n, F) float32, y (n,) bool, w (n,), episode index (n,)."""
    Xs, ys, ws, es = [], [], [], []
    t = time.time()
    for k, i in enumerate(ids):
        if not in_train_subset(i, train_fraction):
            continue
        feats, labels, _, _ = episode_arrays(data, i)
        f = feats.reshape(-1, feats.shape[-1])
        y = labels.reshape(-1) > 0.5
        r = episode_rng(i).random(len(y))
        keep = np.where(y, r < pos_rate, r < neg_rate)
        Xs.append(f[keep]); ys.append(y[keep])
        ws.append(np.where(y[keep], 1.0 / pos_rate, 1.0 / neg_rate).astype(np.float32))
        es.append(np.full(keep.sum(), k, np.int32))
        if (k + 1) % 500 == 0:
            print(f"pass 1: {k + 1}/{len(ids)} episodes, {sum(map(len, ys))} sampled patches ({time.time() - t:.0f}s)",
                  flush=True)
    return np.concatenate(Xs), np.concatenate(ys), np.concatenate(ws), np.concatenate(es)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, type=Path, help="generated/ folder with Train.csv, inputs/, annotations/")
    ap.add_argument("--folds", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--neg-rate", type=float, default=NEG_RATE)
    ap.add_argument("--pos-rate", type=float, default=POS_RATE)
    ap.add_argument("--train-fraction", type=float, default=1.0,
                    help="train the detector on this deterministic fraction of episodes (all are still predicted)")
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
    fold_ids = sorted(set(fold.tolist()))

    Xs, ys, ws, es = sample_training_rows(args.data, ids, args.neg_rate, args.pos_rate, args.train_fraction)
    print(f"training sample: {len(ys)} patches ({ys.sum()} human), {Xs.nbytes / 1e6:.0f} MB", flush=True)
    models, per_fold = {}, {}
    for k in fold_ids:
        tr = fold[es] != k
        clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1, max_leaf_nodes=63,
                                             l2_regularization=1.0, random_state=SEED)
        t = time.time()
        clf.fit(Xs[tr], ys[tr], sample_weight=ws[tr])
        models[k] = clf
        per_fold[str(k)] = {"train_patches": int(tr.sum()), "positives": int(ys[tr].sum()),
                            "fit_seconds": round(time.time() - t, 1)}
        print(f"fold {k}: fit {time.time() - t:.0f}s", flush=True)
    del Xs, ys, ws, es

    # Pass 2: stream held-out predictions and accumulate metrics.
    n = len(ids)
    args.output.mkdir(parents=True, exist_ok=True)
    prob = np.lib.format.open_memmap(args.output / "oof_prob.npy", mode="w+", dtype=np.float16,
                                     shape=(n, 9, hs.GH, hs.GW))
    pos_est = np.full((n, 9, 2), np.nan, np.float32)
    pos_true = np.full((n, 9, 2), np.nan, np.float32)
    counts = np.zeros((n, 9), np.int32)
    inter = np.zeros((n, 9)); union = np.zeros((n, 9)); visible = np.zeros((n, 9), bool)
    ap_scores = {k: [] for k in fold_ids}; ap_labels = {k: [] for k in fold_ids}
    t = time.time()
    for e, i in enumerate(ids):
        feats, labels, pos_true[e], geom = episode_arrays(args.data, i)
        p = models[fold[e]].predict_proba(feats.reshape(-1, feats.shape[-1]))[:, 1].reshape(labels.shape)
        prob[e] = p
        lab, pred = labels > 0.5, p > 0.5
        inter[e], union[e] = (lab & pred).sum((1, 2)), (lab | pred).sum((1, 2))
        visible[e] = lab.sum((1, 2)) >= 3
        pos_est[e], counts[e] = hs.estimate_positions(p, geom)
        # AP on a compact reproducible sample: 20% of episodes, their human patches + 10% of the rest
        if in_train_subset(i + "/ap", 0.2):
            r = episode_rng(i + "/ap").random(lab.size)
            s_ = lab.reshape(-1) | (r < 0.10)
            ap_scores[fold[e]].append(p.reshape(-1)[s_].astype(np.float16))
            ap_labels[fold[e]].append(lab.reshape(-1)[s_])
        if (e + 1) % 500 == 0:
            print(f"pass 2: {e + 1}/{n} ({time.time() - t:.0f}s)", flush=True)

    def ap_of(ks):
        sc = np.concatenate([np.concatenate(ap_scores[k]) for k in ks]).astype(np.float32)
        lb = np.concatenate([np.concatenate(ap_labels[k]) for k in ks])
        return float(average_precision_score(lb, sc, sample_weight=np.where(lb, 1.0, 10.0)))

    for k in fold_ids:
        per_fold[str(k)]["patch_AP"] = ap_of([k])
    detected = np.isfinite(pos_est[..., 0])
    err = np.hypot(*(pos_est - pos_true).transpose(2, 0, 1))
    both = visible & detected
    metrics = {
        "episodes": n, "per_fold": per_fold, "neg_rate": args.neg_rate, "pos_rate": args.pos_rate,
        "train_fraction": args.train_fraction,
        "patch_AP_overall": ap_of(fold_ids),
        "frame_IoU_mean_visible": float((inter[visible] / np.maximum(union[visible], 1)).mean()),
        "frames_visible": int(visible.sum()), "frames_total": int(visible.size),
        "detection_recall": float((detected & visible).sum() / max(visible.sum(), 1)),
        "false_detection_rate": float((detected & ~visible).sum() / max((~visible).sum(), 1)),
        "position_error_m": {q: float(np.nanquantile(err[both], v)) for q, v in
                             (("median", .5), ("p75", .75), ("p90", .9), ("p95", .95))},
        "position_bias_m": {"x": float(np.nanmean((pos_est - pos_true)[both][:, 0])),
                            "z": float(np.nanmean((pos_est - pos_true)[both][:, 1]))},
    }
    prob.flush()
    np.savez_compressed(args.output / "oof_human.npz", ids=np.array(ids), prob_file=np.array("oof_prob.npy"),
                        pos_est=pos_est, counts=counts, pos_true=pos_true)
    (args.output / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps({k: v for k, v in metrics.items() if k != "per_fold"}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
