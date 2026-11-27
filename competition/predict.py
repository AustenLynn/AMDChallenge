"""Fit on all training data and write a Zindi submission for the Test inputs.

Two models:
  baseline  the kit's ExtraTrees on its own features (fit on the full training set)
  human     baseline features + human-state risk features. Stage models are fit on the full set:
            patch detector (training-only masks as labels), per-frame root correction (fit on OOF
            descriptors from refine_human, matching how features were produced in validation), and
            ExtraTrees on [baseline, risk features from OOF positions].

Test inputs are used for inference only: no labels, fitting or tuning touch them. The output is
validated against SampleSubmission.csv (same IDs in the same order, nine targets, finite, in [0, 1]).

  python -m competition.predict baseline --train data/combined/Train.csv \
      --baseline-cache outputs/combined_folds3/baseline/features_cache.npz \
      --test Test.csv --sample SampleSubmission.csv --kit Phase1TrainGenerator --output submissions/baseline.csv
  python -m competition.predict human --train data/combined/Train.csv \
      --baseline-cache outputs/combined_folds3/baseline/features_cache.npz \
      --refined data/cache/combined_folds3/oof_human_learned.npz \
      --risk-cache outputs/combined_folds3/human/risk_features.npz \
      --test Test.csv --sample SampleSubmission.csv --kit Phase1TrainGenerator --output submissions/human.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

from competition import human_state as hs
from competition import risk_features as rf
from competition.cv_baseline import load_kit_baseline, read_table
from competition.evaluate import TARGETS, EvaluationError, _read_rows
from competition.human_detector_cv import NEG_RATE, SEED, sample_training_rows
from competition.refine_human import MIN_PATCHES


def read_test(test_csv: Path) -> tuple[list[str], list[Path]]:
    with open(test_csv, newline="") as fh:
        rows = list(csv.DictReader(fh))
    return [r["ID"] for r in rows], [test_csv.parent / r["sequence_path"] for r in rows]


def fill(a: np.ndarray) -> np.ndarray:
    return np.nan_to_num(a, nan=-1.0, posinf=99.0, neginf=-99.0)


def load_cache(path: Path, ids: list[str], key: str = "X") -> np.ndarray:
    with np.load(path) as z:
        if z["ids"].tolist() != ids:
            raise ValueError(f"{path}: IDs/order differ from the training CSV")
        return z[key]


def write_submission(path: Path, ids: list[str], pred: np.ndarray, sample: Path) -> dict:
    if not (np.isfinite(pred).all() and (pred >= 0).all() and (pred <= 1).all()):
        raise ValueError("predictions must be finite and in [0, 1]")
    with open(sample, newline="") as fh:
        sample_ids = [r["ID"] for r in csv.DictReader(fh)]
    if sample_ids != ids:
        raise ValueError("Test IDs differ from SampleSubmission order")
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(("ID",) + TARGETS)
        for i, row in zip(ids, pred):
            w.writerow([i] + [repr(float(v)) for v in row])
    _read_rows(path, "submission")  # same validation as the scorer
    mono = bool((np.diff(pred.reshape(-1, 3, 3), axis=2) >= -1e-12).all())
    return {"rows": len(ids), "path": str(path), "monotone_within_action": mono,
            "mean_by_target": dict(zip(TARGETS, np.round(pred.mean(0), 4).tolist()))}


def test_baseline_features(kit, paths: list[Path]) -> np.ndarray:
    return np.stack([kit.features(p) for p in paths])


def run_baseline(args) -> dict:
    kit, _ = load_kit_baseline(args.kit)
    ids, _, y = read_table(args.train)
    Xb = load_cache(args.baseline_cache, ids)
    test_ids, test_paths = read_test(args.test)
    Xt = test_baseline_features(kit, test_paths)
    model = kit.make_model().fit(Xb, y)
    return write_submission(args.output, test_ids, model.predict(Xt), args.sample)


def run_human(args) -> dict:
    kit, _ = load_kit_baseline(args.kit)
    ids, _, y = read_table(args.train)
    data = args.train.parent
    Xb = load_cache(args.baseline_cache, ids)
    R = fill(load_cache(args.risk_cache, ids, "est"))
    with np.load(args.refined) as z:
        if z["ids"].tolist() != ids:
            raise ValueError(f"{args.refined}: IDs/order differ from the training CSV")
        D, MED, RN, AN, pos_true = z["D"], z["MED"], z["RN"], z["AN"], z["pos_true"]
    test_ids, test_paths = read_test(args.test)
    t0 = time.time()

    # 1. Patch detector on all training episodes.
    Xs, ys, ws, _ = sample_training_rows(data, ids, NEG_RATE, args.pos_rate, args.train_fraction)
    det = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1, max_leaf_nodes=63,
                                         l2_regularization=1.0, random_state=SEED).fit(Xs, ys, sample_weight=ws)
    del Xs, ys, ws
    print(f"detector fit ({time.time() - t0:.0f}s)", flush=True)

    # 2. Root correction on all training frames (OOF descriptors, as in validation).
    has = np.isfinite(D[..., 0])
    regs = []
    for tgt in (((pos_true - MED) * RN).sum(-1), ((pos_true - MED) * AN).sum(-1)):
        m = has & np.isfinite(tgt)
        regs.append(HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=31,
                                                  loss="absolute_error", random_state=41).fit(D[m], tgt[m]))

    # 3. Test perception -> positions -> risk features.
    Rt = np.empty((len(test_ids), len(rf.FEATURE_NAMES)), np.float32)
    vis = []
    for e, p in enumerate(test_paths):
        with np.load(p) as z:
            feats, g = hs.episode_patch_features(z)
            prob = det.predict_proba(feats.reshape(-1, feats.shape[-1]))[:, 1].reshape(9, hs.GH, hs.GW).astype(np.float32)
            _, counts = hs.estimate_positions(prob, g, min_patches=MIN_PATCHES)
            pos = np.full((9, 2), np.nan)
            for f in range(9):
                if counts[f] < MIN_PATCHES:
                    continue
                r = hs.frame_descriptor(prob[f], g["points"][f], g["camera"][f], f)
                if r is None:
                    continue
                d, med, rn, an = r
                a, c = (reg.predict(d[None])[0] for reg in regs)
                pos[f] = med + a * rn + c * an
            Rt[e] = rf.episode_features(z, pos, counts, g["points"][-1], prob[-1])
            vis.append(np.isfinite(pos[:, 0]).sum())
        if (e + 1) % 500 == 0:
            print(f"test perception {e + 1}/{len(test_ids)} ({time.time() - t0:.0f}s)", flush=True)

    # 4. Risk model on all training episodes.
    Xt_b = test_baseline_features(kit, test_paths) if args.features == "both" else None
    if args.features == "human":
        model = kit.make_model().fit(R, y)
        pred = model.predict(fill(Rt))
    else:
        model = kit.make_model().fit(np.hstack([Xb, R]), y)
        pred = model.predict(np.hstack([Xt_b, fill(Rt)]))
    info = write_submission(args.output, test_ids, pred, args.sample)
    vis = np.array(vis)
    train_vis = np.isfinite(load_cache(args.refined, ids, "pos_est")[..., 0]).sum(1)
    info["visible_frames_mean"] = {"test": float(vis.mean()), "train_oof": float(train_vis.mean())}
    info["test_episodes_without_detection"] = int((vis == 0).sum())
    return info


def run_blend(args) -> dict:
    """ET + per-target HGB + aux-only MLP (mirror aug, several seeds) on risk + intent features, equal weights."""
    import torch
    from types import SimpleNamespace
    from competition import intent_features as itf
    from competition.cv_risk_models import PerTargetHGB, monotone
    from competition.nn_model import mirror_signs, train_fold
    from competition.tensor_cache import aux_vector

    kit, _ = load_kit_baseline(args.kit)
    ids, _, y = read_table(args.train)
    data = args.train.parent
    R = load_cache(args.risk_cache, ids, "est")
    I = load_cache(args.intent, ids, "I")
    with np.load(args.refined) as z:
        if z["ids"].tolist() != ids:
            raise ValueError(f"{args.refined}: IDs/order differ from the training CSV")
        D, MED, RN, AN, pos_true = z["D"], z["MED"], z["RN"], z["AN"], z["pos_true"]
    test_ids, test_paths = read_test(args.test)
    t0 = time.time()
    Xs, ys, ws, _ = sample_training_rows(data, ids, NEG_RATE, args.pos_rate, args.train_fraction)
    det = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1, max_leaf_nodes=63,
                                         l2_regularization=1.0, random_state=SEED).fit(Xs, ys, sample_weight=ws)
    del Xs, ys, ws
    print(f"detector fit ({time.time() - t0:.0f}s)", flush=True)
    has = np.isfinite(D[..., 0])
    regs = []
    for tgt in (((pos_true - MED) * RN).sum(-1), ((pos_true - MED) * AN).sum(-1)):
        m = has & np.isfinite(tgt)
        regs.append(HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=31,
                                                  loss="absolute_error", random_state=41).fit(D[m], tgt[m]))
    Rt = np.empty((len(test_ids), R.shape[1]), np.float32)
    It = np.empty((len(test_ids), I.shape[1]), np.float32)
    At_raw = []
    vis = []
    for e, p in enumerate(test_paths):
        with np.load(p) as z:
            feats, g = hs.episode_patch_features(z)
            prob = det.predict_proba(feats.reshape(-1, feats.shape[-1]))[:, 1].reshape(9, hs.GH, hs.GW).astype(np.float32)
            _, counts = hs.estimate_positions(prob, g, min_patches=MIN_PATCHES)
            pos = np.full((9, 2), np.nan)
            for f in range(9):
                if counts[f] < MIN_PATCHES:
                    continue
                r = hs.frame_descriptor(prob[f], g["points"][f], g["camera"][f], f)
                if r is None:
                    continue
                d, med, rn, an = r
                a, c = (reg.predict(d[None])[0] for reg in regs)
                pos[f] = med + a * rn + c * an
            Rt[e] = rf.episode_features(z, pos, counts, g["points"][-1], prob[-1])
            It[e] = itf.episode_intent(z["telemetry"].astype(np.float64), pos, counts)
            At_raw.append(aux_vector(z, np.hstack([Rt[e], It[e]])))
            vis.append(np.isfinite(pos[:, 0]).sum())
        if (e + 1) % 500 == 0:
            print(f"test perception {e + 1}/{len(test_ids)} ({time.time() - t0:.0f}s)", flush=True)

    X, Xt = fill(np.hstack([R, I])), fill(np.hstack([Rt, It]))
    p_et = kit.make_model().fit(X, y).predict(Xt)
    p_hgb = PerTargetHGB(max_iter=400, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=20,
                         l2_regularization=1.0).fit(X, y).predict(Xt)
    print(f"trees done ({time.time() - t0:.0f}s)", flush=True)

    # aux MLP: train on all training rows, predict test rows (test labels are never used)
    A_tr = np.load(args.cache / "aux.npy")
    if json.loads((args.cache / "ids.json").read_text()) != ids:
        raise ValueError("tensor cache IDs/order differ from the training CSV")
    names = json.loads((args.cache / "aux_names.json").read_text())
    A_all = np.vstack([A_tr, np.stack(At_raw)]).astype(np.float32)
    y_all = np.vstack([y, np.zeros((len(test_ids), 9))])
    tr, te = np.arange(len(ids)), np.arange(len(ids), len(ids) + len(test_ids))
    nn_args = SimpleNamespace(aux_only=True, mirror_aug=True, epochs=35, batch=64, lr=1e-3, weight_decay=1e-3,
                              width=32, dropout=0.3, stem_stride=1, eval_every=10 ** 9)
    torch.set_num_threads(4)
    dummy_X = np.zeros((len(A_all), 1, 1, 1, 1), np.float16)
    preds = []
    for k in range(args.nn_seeds):
        p, _, _, _ = train_fold(dummy_X, A_all, y_all, tr, te, nn_args, torch.device("cpu"), lambda m: None,
                                41 + 1000 * k, mirror_signs(names))
        preds.append(p)
    p_mlp = np.mean(preds, 0)
    pred = monotone((p_et + p_hgb + p_mlp) / 3)
    info = write_submission(args.output, test_ids, pred, args.sample)
    info["components_mean_abs_diff"] = {"et_vs_hgb": float(np.abs(p_et - p_hgb).mean()),
                                        "et_vs_mlp": float(np.abs(p_et - p_mlp).mean())}
    vis = np.array(vis)
    info["visible_frames_mean_test"] = float(vis.mean())
    info["test_episodes_without_detection"] = int((vis == 0).sum())
    return info


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", choices=("baseline", "human", "blend"))
    ap.add_argument("--train", required=True, type=Path)
    ap.add_argument("--baseline-cache", required=True, type=Path)
    ap.add_argument("--refined", type=Path)
    ap.add_argument("--risk-cache", type=Path)
    ap.add_argument("--intent", type=Path, help="blend: intent features npz from cv_risk_models")
    ap.add_argument("--cache", type=Path, help="blend: tensor cache dir (aux.npy, ids.json, aux_names.json)")
    ap.add_argument("--nn-seeds", type=int, default=5)
    ap.add_argument("--test", required=True, type=Path)
    ap.add_argument("--sample", required=True, type=Path)
    ap.add_argument("--kit", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--pos-rate", type=float, default=0.5)
    ap.add_argument("--train-fraction", type=float, default=1.0, help="detector training episode fraction")
    ap.add_argument("--features", choices=("human", "both"), default="human",
                    help="risk model inputs: human-state features only (best cross-seed CV) or baseline + human")
    args = ap.parse_args(argv)
    if args.model in ("human", "blend") and not (args.refined and args.risk_cache):
        ap.error("human/blend models need --refined and --risk-cache")
    if args.model == "blend" and not (args.intent and args.cache):
        ap.error("blend model needs --intent and --cache")
    try:
        info = {"baseline": run_baseline, "human": run_human, "blend": run_blend}[args.model](args)
    except (ValueError, EvaluationError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(info, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
