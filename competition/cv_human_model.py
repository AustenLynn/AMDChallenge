"""Out-of-fold comparison: supplied baseline features vs. adding human-state risk features.

Inputs: the generated dataset, its folds, the baseline feature cache from competition.cv_baseline and
the OOF human estimates from competition.human_detector_cv (so perception for each episode comes from
a detector that never saw it). The 'oracle' variant uses the training-only annotated positions and is an
upper-bound diagnostic only; it can never be used at inference.

  python -m competition.cv_human_model --data data/reference/generated --folds artifacts/reference_folds.csv \
      --baseline-cache outputs/cv_baseline/features_cache.npz --human data/cache/human_reference/oof_human.npz \
      --kit Phase1TrainGenerator --output outputs/cv_human
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

from competition import human_state as hs
from competition.human_detector_cv import load_prob
from competition import risk_features as rf
from competition.cv_baseline import cross_validate, load_kit_baseline, per_target_rmse, read_table
from competition.evaluate import TARGETS


def build_risk(data: Path, ids, pos: np.ndarray, counts: np.ndarray, prob: np.ndarray | None) -> np.ndarray:
    out = np.empty((len(ids), len(rf.FEATURE_NAMES)), np.float32)
    t = time.time()
    for k, i in enumerate(ids):
        with np.load(data / "inputs" / f"{i}.npz") as z:
            _, g = hs.episode_patch_features(z)
            out[k] = rf.episode_features(z, pos[k], counts[k], g["points"][-1],
                                         None if prob is None else prob[k][-1].astype(np.float32))
        if (k + 1) % 300 == 0:
            print(f"risk features {k + 1}/{len(ids)} ({time.time() - t:.0f}s)", flush=True)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--folds", required=True, type=Path)
    ap.add_argument("--baseline-cache", required=True, type=Path)
    ap.add_argument("--human", required=True, type=Path)
    ap.add_argument("--kit", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    args = ap.parse_args(argv)

    ids, _, y = read_table(args.data / "Train.csv")
    with open(args.folds, newline="") as fh:
        folds = {r["ID"]: int(r["fold"]) for r in csv.DictReader(fh)}
    fold = np.array([folds[i] for i in ids])
    with np.load(args.baseline_cache) as z:
        assert z["ids"].tolist() == ids, "baseline cache IDs/order differ from Train.csv"
        Xb = z["X"]
    with np.load(args.human) as z:
        assert z["ids"].tolist() == ids, "human OOF IDs/order differ from Train.csv"
        pos_est, counts, pos_true, prob = z["pos_est"], z["counts"], z["pos_true"], load_prob(args.human, z)

    args.output.mkdir(parents=True, exist_ok=True)
    cache = args.output / "risk_features.npz"
    if cache.is_file():
        with np.load(cache) as z:
            R_est, R_true = z["est"], z["true"]
    else:
        R_est = build_risk(args.data, ids, pos_est, counts, prob)
        R_true = build_risk(args.data, ids, pos_true, np.full_like(counts, 99), None)
        np.savez(cache, est=R_est, true=R_true, names=np.array(rf.FEATURE_NAMES), ids=np.array(ids))

    kit, _ = load_kit_baseline(args.kit)
    fill = lambda a: np.nan_to_num(a, nan=-1.0, posinf=99.0, neginf=-99.0)
    variants = {
        "baseline": Xb,
        "human_only": fill(R_est),
        "baseline+human": np.hstack([Xb, fill(R_est)]),
        "baseline+human_oracle": np.hstack([Xb, fill(R_true)]),
    }
    results = {}
    for name, X in variants.items():
        print(f"== {name} ({X.shape[1]} features)", flush=True)
        oof, const, per_fold = cross_validate(X, y, fold, kit.make_model)
        r = per_target_rmse(y, oof)
        results[name] = {"score": 1 - float(r.mean()), "rmse_by_target": dict(zip(TARGETS, map(float, r))),
                         "per_fold": per_fold}
        np.save(args.output / f"oof_{name}.npy", oof)
    (args.output / "metrics.json").write_text(json.dumps(results, indent=2))
    print(json.dumps({k: round(v["score"], 4) for k, v in results.items()}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
