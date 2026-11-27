"""Spatio-temporal risk network on cached patch-grid tensors (PyTorch; CPU, CUDA or ROCm).

Per-frame CNN (shared weights, CoordConv) -> temporal 1-D convolution over the 9 frames -> fused with an
aux MLP (telemetry + engineered features) -> 9 outputs. The head is monotone over horizons by
construction: p1 = s(a), p2 = p1 + (1 - p1) s(b), p3 = p2 + (1 - p2) s(c) per action. Trained with MSE,
which matches the per-column RMSE metric. ROCm builds of PyTorch expose AMD GPUs as torch.cuda.

  python -m competition.nn_model --cache data/cache/tensors_combined --data data/combined \
      --folds data/combined/folds3.csv --output outputs/combined_folds3/nn --epochs 30
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from competition.cv_baseline import per_target_rmse, read_table
from competition.evaluate import TARGETS


MIRROR_NEGATE_SUFFIXES = ("_z", "_heading", "goal_z")
MIRROR_NEGATE_NAMES = {"h_side_now", "h_vz", "h_v_side", "h_v9_side", "goal_side", "pending_w", "heading_sin", "dv_side"}


def mirror_signs(names: list[str]) -> np.ndarray:
    """Sign per aux column under a left-right mirror of the world (episode z -> -z, yaw -> -yaw).

    Telemetry z, heading and goal side flip; angular velocity flips; lateral human features flip.
    Distances, forward quantities, speeds and absolute lateral offsets are invariant.
    """
    sign = np.ones(len(names), np.float32)
    for k, n in enumerate(names):
        if n.startswith("tel") and n.endswith(MIRROR_NEGATE_SUFFIXES):
            sign[k] = -1
        elif n.startswith("angvel") or n in MIRROR_NEGATE_NAMES:
            sign[k] = -1
    return sign


def seed_everything(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def monotone_head(logits: torch.Tensor) -> torch.Tensor:
    s = torch.sigmoid(logits.view(-1, 3, 3))
    p1 = s[..., 0]
    p2 = p1 + (1 - p1) * s[..., 1]
    p3 = p2 + (1 - p2) * s[..., 2]
    return torch.stack([p1, p2, p3], -1).reshape(-1, 9)


class AuxNet(nn.Module):
    """MLP on the aux vector only (benchmark for how much the frames add)."""

    def __init__(self, aux_dim: int, dropout: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(aux_dim, 256), nn.ReLU(inplace=True), nn.Dropout(dropout),
                                 nn.Linear(256, 256), nn.ReLU(inplace=True), nn.Dropout(dropout), nn.Linear(256, 9))

    def forward(self, x, aux):
        return monotone_head(self.net(aux))


class RiskNet(nn.Module):
    def __init__(self, channels: int, aux_dim: int, width: int = 32, dropout: float = 0.2, stem_stride: int = 1):
        super().__init__()
        c = channels + 2  # CoordConv x/y
        w = width

        def block(i, o, s):
            return nn.Sequential(nn.Conv2d(i, o, 3, s, 1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))

        self.frame = nn.Sequential(block(c, w, stem_stride), block(w, w, 1), block(w, 2 * w, 2), block(2 * w, 2 * w, 1),
                                   block(2 * w, 4 * w, 2), block(4 * w, 4 * w, 2))
        f = 8 * w  # avg + max pooled
        self.temporal = nn.Sequential(nn.Conv1d(f, 4 * w, 3, padding=1), nn.ReLU(inplace=True),
                                      nn.Conv1d(4 * w, 4 * w, 3, padding=1), nn.ReLU(inplace=True))
        self.aux = nn.Sequential(nn.Linear(aux_dim, 128), nn.ReLU(inplace=True), nn.Linear(128, 128), nn.ReLU(inplace=True))
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(4 * w * 2 + 128, 256), nn.ReLU(inplace=True),
                                  nn.Dropout(dropout), nn.Linear(256, 9))
        self.register_buffer("coords", torch.empty(0), persistent=False)

    def _coords(self, h, w, device):
        if self.coords.shape[-2:] != (h, w) or self.coords.device != device:
            ys = torch.linspace(-1, 1, h, device=device).view(h, 1).expand(h, w)
            xs = torch.linspace(-1, 1, w, device=device).view(1, w).expand(h, w)
            self.coords = torch.stack([xs, ys])
        return self.coords

    def forward(self, x, aux):
        b, t, c, h, w = x.shape
        x = x.reshape(b * t, c, h, w)
        x = torch.cat([x, self._coords(h, w, x.device).expand(b * t, 2, h, w)], 1)
        f = self.frame(x)
        f = torch.cat([f.mean((2, 3)), f.amax((2, 3))], 1).view(b, t, -1).transpose(1, 2)  # (b, f, t)
        g = self.temporal(f)
        g = torch.cat([g.mean(2), g[:, :, -1]], 1)  # sequence summary + last-frame state
        return monotone_head(self.head(torch.cat([g, self.aux(aux)], 1)))


def train_fold(X, A, y, tr, va, args, device, log, seed, signs=None):
    seed_everything(seed)
    mu, sd = A[tr].mean(0), A[tr].std(0) + 1e-6
    norm = lambda a: ((a - mu) / sd).clip(-6, 6).astype(np.float32)
    A_n = norm(A)
    A_m = norm(A * signs) if signs is not None else None   # mirrored aux, normalised with the same stats
    if args.aux_only:
        model = AuxNet(A.shape[1], args.dropout).to(device)
    else:
        model = RiskNet(X.shape[2], A.shape[1], args.width, args.dropout, args.stem_stride).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    steps = args.epochs * int(np.ceil(len(tr) / args.batch))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps, pct_start=0.15)
    yt = torch.from_numpy(y.astype(np.float32))
    rng = np.random.default_rng(seed)

    def batches(idx, shuffle, augment=False):
        idx = rng.permutation(idx) if shuffle else idx
        for s in range(0, len(idx), args.batch):
            j = np.sort(idx[s:s + args.batch])
            xb = X[j].astype(np.float32) if not args.aux_only else np.zeros((len(j), 1, 1, 1, 1), np.float32)
            ab = A_n[j].copy()
            if augment and A_m is not None:
                flip = rng.random(len(j)) < 0.5
                if not args.aux_only:
                    xb[flip] = xb[flip][..., ::-1]
                ab[flip] = A_m[j][flip]
            yield (torch.from_numpy(np.ascontiguousarray(xb)).to(device), torch.from_numpy(ab).to(device),
                   yt[j].to(device), j)

    def predict(idx):
        model.eval()
        out = np.zeros((len(idx), 9), np.float32)
        pos = {k: n for n, k in enumerate(idx)}
        with torch.no_grad():
            for xb, ab, _, j in batches(idx, False):
                out[[pos[k] for k in j]] = model(xb, ab).cpu().numpy()
        return out

    history = []
    for ep in range(args.epochs):
        model.train()
        t0, tot, n = time.time(), 0.0, 0
        for xb, ab, yb, _ in batches(tr, True, augment=args.mirror_aug):
            loss = ((model(xb, ab) - yb) ** 2).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item() * len(yb); n += len(yb)
        if (ep + 1) % args.eval_every == 0 or ep == args.epochs - 1:
            p = predict(va)
            s = 1 - float(per_target_rmse(y[va], p).mean())
            history.append({"epoch": ep + 1, "train_mse": tot / n, "val_score": s})
            log(f"  epoch {ep + 1:3d} train_mse {tot / n:.4f} val_score {s:.4f} ({time.time() - t0:.0f}s/epoch)")
    return predict(va), history, model, (mu, sd)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", required=True, type=Path)
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--folds", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--width", type=int, default=32)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--stem-stride", type=int, default=1, help="2 halves the first-layer resolution (faster on CPU)")
    ap.add_argument("--seed", type=int, default=41)
    ap.add_argument("--only-fold", type=int)
    ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--seeds", type=int, default=1, help="average predictions of this many seeds per fold")
    ap.add_argument("--mirror-aug", action="store_true", help="random left-right mirror of frames and aux signs")
    ap.add_argument("--aux-only", action="store_true", help="MLP on aux features only (no frames)")
    args = ap.parse_args(argv)
    torch.set_num_threads(args.threads)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ids, _, y = read_table(args.data / "Train.csv")
    if json.loads((args.cache / "ids.json").read_text()) != ids:
        print("error: tensor cache IDs/order differ from Train.csv", file=sys.stderr)
        return 1
    with open(args.folds, newline="") as fh:
        folds = {r["ID"]: int(r["fold"]) for r in csv.DictReader(fh)}
    fold = np.array([folds[i] for i in ids])
    X = np.load(args.cache / "frames.npy", mmap_mode="r")
    A = np.load(args.cache / "aux.npy")
    signs = None
    if args.mirror_aug:
        names = json.loads((args.cache / "aux_names.json").read_text())
        signs = mirror_signs(names)
    args.output.mkdir(parents=True, exist_ok=True)
    logf = open(args.output / "train.log", "a")

    def log(msg):
        print(msg, flush=True); logf.write(msg + "\n"); logf.flush()

    log(f"device {device} torch {torch.__version__} X {X.shape} aux {A.shape} args {vars(args)}")
    oof = np.full_like(y, np.nan, dtype=np.float32)
    report = {"args": {k: str(v) for k, v in vars(args).items()}, "device": str(device), "folds": {}}
    for k in sorted(set(fold.tolist())):
        if args.only_fold is not None and k != args.only_fold:
            continue
        tr, va = np.flatnonzero(fold != k), np.flatnonzero(fold == k)
        log(f"fold {k}: train {len(tr)} val {len(va)}")
        ps, hists = [], []
        for sd_ in range(args.seeds):
            p, hist, _, _ = train_fold(X, A, y, tr, va, args, device, log, args.seed + 1000 * sd_, signs)
            ps.append(p); hists.append(hist)
            if args.seeds > 1:
                log(f"  seed {sd_}: {1 - float(per_target_rmse(y[va], p).mean()):.4f}  "
                    f"ensemble so far {1 - float(per_target_rmse(y[va], np.mean(ps, 0)).mean()):.4f}")
        p = np.mean(ps, 0)
        oof[va] = p
        report["folds"][str(k)] = {"score": 1 - float(per_target_rmse(y[va], p).mean()), "history": hists}
    done = np.isfinite(oof[:, 0])
    r = per_target_rmse(y[done], oof[done])
    report.update(rows=int(done.sum()), score=1 - float(r.mean()), rmse_by_target=dict(zip(TARGETS, map(float, r))))
    np.save(args.output / "oof_nn.npy", oof)
    (args.output / "metrics.json").write_text(json.dumps(report, indent=2))
    log(json.dumps({"score": report["score"], "folds": {k: v["score"] for k, v in report["folds"].items()}}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
