"""OOF comparison of risk models on cached human-state features (+ intent features).

Reuses the risk-feature cache from competition.cv_human_model (positions from OOF perception) and the
OOF refined positions, adds intent features, and compares ExtraTrees and per-target gradient boosting,
with optional horizon-monotone projection (pool-adjacent-violators over the three horizons).

  python -m competition.cv_risk_models --data data/combined --folds data/combined/folds3.csv \
      --risk-cache outputs/combined_folds3/human/risk_features.npz \
      --refined data/cache/combined_folds3/oof_human_learned.npz --kit Phase1TrainGenerator \
      --output outputs/combined_folds3/risk_models
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from competition import intent_features as itf
from competition.cv_baseline import load_kit_baseline, per_target_rmse, read_table
from competition.evaluate import TARGETS


def fill(a):
    return np.nan_to_num(a, nan=-1.0, posinf=99.0, neginf=-99.0)


def monotone(pred: np.ndarray) -> np.ndarray:
    """Least-squares projection of each action's three horizons onto non-decreasing sequences."""
    out = pred.reshape(-1, 3, 3).copy()
    for _ in range(2):  # PAV on 3 points: at most two merges
        a, b, c = out[..., 0], out[..., 1], out[..., 2]
        m = a > b
        avg = (a + b) / 2
        out[..., 0] = np.where(m, avg, a); out[..., 1] = np.where(m, avg, b)
        a, b, c = out[..., 0], out[..., 1], out[..., 2]
        m = b > c
        avg = (b + c) / 2
        out[..., 1] = np.where(m, avg, b); out[..., 2] = np.where(m, avg, c)
        # merged pairs may now violate with the third element: average all three
        a, b, c = out[..., 0], out[..., 1], out[..., 2]
        m = (a > b) | (b > c)
        avg3 = (a + b + c) / 3
        for k in range(3):
            out[..., k] = np.where(m, avg3, out[..., k])
    return np.clip(out.reshape(-1, 9), 0, 1)


class PerTargetHGB:
    def __init__(self, **kw):
        self.kw = kw

    def fit(self, X, y):
        self.models = [HistGradientBoostingRegressor(random_state=41, **self.kw).fit(X, y[:, j]) for j in range(y.shape[1])]
        return self

    def predict(self, X):
        return np.clip(np.column_stack([m.predict(X) for m in self.models]), 0, 1)


def oof(make, X, y, fold):
    pred = np.zeros_like(y)
    for k in sorted(set(fold.tolist())):
        tr, va = fold != k, fold == k
        pred[va] = make().fit(X[tr], y[tr]).predict(X[va])
    return pred


def score(y, p, fold):
    r = per_target_rmse(y, p)
    per_fold = [1 - float(per_target_rmse(y[fold == k], p[fold == k]).mean()) for k in sorted(set(fold.tolist()))]
    return {"score": 1 - float(r.mean()), "per_fold": per_fold, "rmse_by_target": dict(zip(TARGETS, map(float, r)))}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--folds", required=True, type=Path)
    ap.add_argument("--risk-cache", required=True, type=Path)
    ap.add_argument("--refined", required=True, type=Path)
    ap.add_argument("--kit", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    args = ap.parse_args(argv)

    ids, _, y = read_table(args.data / "Train.csv")
    with open(args.folds, newline="") as fh:
        folds = {r["ID"]: int(r["fold"]) for r in csv.DictReader(fh)}
    fold = np.array([folds[i] for i in ids])
    with np.load(args.risk_cache) as z:
        assert z["ids"].tolist() == ids
        R = z["est"]
    with np.load(args.refined) as z:
        assert z["ids"].tolist() == ids
        pos, counts = z["pos_est"], z["counts"]
    t = time.time()
    I = np.stack([itf.episode_intent(np.load(args.data / "inputs" / f"{i}.npz")["telemetry"].astype(np.float64),
                                     pos[k], counts[k]) for k, i in enumerate(ids)])
    print(f"intent features {I.shape} ({time.time() - t:.0f}s)", flush=True)
    kit, _ = load_kit_baseline(args.kit)
    Xr, Xri = fill(R), fill(np.hstack([R, I]))
    hgb = lambda: PerTargetHGB(max_iter=400, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=20, l2_regularization=1.0)
    runs = {
        "ET risk": (kit.make_model, Xr),
        "ET risk+intent": (kit.make_model, Xri),
        "HGB risk+intent": (hgb, Xri),
    }
    results, preds = {}, {}
    for name, (make, X) in runs.items():
        t = time.time()
        p = oof(make, X, y, fold)
        preds[name] = p
        results[name] = score(y, p, fold)
        results[name + " +mono"] = score(y, monotone(p), fold)
        print(f"{name}: {results[name]['score']:.4f}  +mono {results[name + ' +mono']['score']:.4f}  ({time.time() - t:.0f}s)", flush=True)
    blend = monotone((preds["ET risk+intent"] + preds["HGB risk+intent"]) / 2)
    results["blend ET+HGB (risk+intent) +mono"] = score(y, blend, fold)
    print(f"blend: {results['blend ET+HGB (risk+intent) +mono']['score']:.4f}")
    args.output.mkdir(parents=True, exist_ok=True)
    np.savez(args.output / "intent_features.npz", I=I, names=np.array(itf.FEATURE_NAMES), ids=np.array(ids))
    (args.output / "metrics.json").write_text(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
