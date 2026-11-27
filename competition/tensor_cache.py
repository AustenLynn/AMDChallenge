"""Per-episode tensors for the neural model: 9 frames x C channels on the 48 x 64 patch grid, plus aux vector.

Channels (all from inference-permitted arrays, except `human_prob`, which comes from a patch detector;
for training rows it must be out-of-fold, for Test it comes from a detector fit on training data):
  r, g, b, depth/8, height, ground_dist/8, bg_residual, depth_rel_row, human_prob
Aux: telemetry (9x9), angular velocity (9) and engineered risk/intent features.

  python -m competition.tensor_cache --data data/combined --human data/cache/combined_folds3/oof_human.npz \
      --risk-cache outputs/combined_folds3/human/risk_features.npz \
      --intent outputs/combined_folds3/risk_models/intent_features.npz --output data/cache/tensors_combined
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

CHANNELS = ("r", "g", "b", "depth", "height", "ground_dist", "bg_residual", "depth_rel_row", "human_prob")
_IDX = {n: hs.PATCH_FEATURES.index(n) for n in ("r", "g", "b", "height", "ground_dist", "bg_residual", "depth_rel_row")}
_IDX["depth"] = hs.PATCH_FEATURES.index("depth_med")


def frame_tensor(feats: np.ndarray, prob: np.ndarray) -> np.ndarray:
    """(9, GH, GW, F) patch features + (9, GH, GW) probability -> (9, C, GH, GW) float16, scaled to ~[-1, 1]."""
    f = lambda n: feats[..., _IDX[n]]
    ch = [f("r"), f("g"), f("b"),
          np.clip(f("depth"), 0, 8) / 8.0,
          np.clip(f("height"), -0.5, 2.5) / 2.0,
          np.clip(f("ground_dist"), 0, 8) / 8.0,
          np.clip(f("bg_residual"), -2, 2) / 2.0,
          np.clip(f("depth_rel_row"), -4, 4) / 4.0,
          prob]
    x = np.stack(ch, 1)
    return np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float16)


def aux_vector(z, engineered: np.ndarray) -> np.ndarray:
    tel = z["telemetry"].astype(np.float32).reshape(-1)
    av = z["angular_velocity"].astype(np.float32)
    return np.concatenate([tel, av, np.nan_to_num(engineered, nan=-1.0, posinf=99.0, neginf=-99.0)]).astype(np.float32)


def build(paths: list[Path], probs: np.ndarray, engineered: np.ndarray, out: Path) -> dict:
    n = len(paths)
    out.mkdir(parents=True, exist_ok=True)
    X = np.lib.format.open_memmap(out / "frames.npy", mode="w+", dtype=np.float16,
                                  shape=(n, 9, len(CHANNELS), hs.GH, hs.GW))
    A = None
    t = time.time()
    for k, p in enumerate(paths):
        with np.load(p) as z:
            feats, _ = hs.episode_patch_features(z)
            X[k] = frame_tensor(feats, probs[k].astype(np.float32))
            a = aux_vector(z, engineered[k])
        if A is None:
            A = np.empty((n, len(a)), np.float32)
        A[k] = a
        if (k + 1) % 500 == 0:
            print(f"tensors {k + 1}/{n} ({time.time() - t:.0f}s)", flush=True)
    X.flush()
    np.save(out / "aux.npy", A)
    return {"episodes": n, "channels": list(CHANNELS), "aux_dim": int(A.shape[1]), "frames_GB": X.nbytes / 1e9}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--human", required=True, type=Path, help="OOF detector output with ids and prob")
    ap.add_argument("--risk-cache", required=True, type=Path)
    ap.add_argument("--intent", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    args = ap.parse_args(argv)
    with open(args.data / "Train.csv", newline="") as fh:
        ids = [r["ID"] for r in csv.DictReader(fh)]
    with np.load(args.human) as z:
        assert z["ids"].tolist() == ids, "detector OOF order differs"
        probs = load_prob(args.human, z)
    with np.load(args.risk_cache) as z:
        assert z["ids"].tolist() == ids
        R = z["est"]
    with np.load(args.intent) as z:
        assert z["ids"].tolist() == ids
        I = z["I"]
    info = build([args.data / "inputs" / f"{i}.npz" for i in ids], probs, np.hstack([R, I]), args.output)
    tel_cols = ["x", "y", "z", "heading", "pending_v", "ref_speed", "goal_x", "goal_y", "goal_z"]
    names = [f"tel{f}_{c}" for f in range(9) for c in tel_cols] + [f"angvel{f}" for f in range(9)]
    with np.load(args.risk_cache) as z:
        names += [str(n) for n in z["names"]]
    with np.load(args.intent) as z:
        names += [str(n) for n in z["names"]]
    (args.output / "aux_names.json").write_text(json.dumps(names))
    (args.output / "ids.json").write_text(json.dumps(ids))
    (args.output / "info.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
