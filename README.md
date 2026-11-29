# AMD Global Physical AI Behavioral Safety Challenge — Phase 1

Predict, from 0.9 s of onboard RGB-D frames and robot telemetry, the probability of a safety event
within 1, 2 and 3 s if the robot continues, slows to 35 % or stops (nine probabilities per episode).
Score = 1 − mean of the nine per-column RMSEs ([competition page](https://zindi.world/competitions/amd-global-physical-ai-safety-challenge)).

**Current best:** public leaderboard **0.8224** (submission 04), local 3-fold CV 0.8139 on 23,727
self-generated training episodes.

| Submission | Model | Training episodes | Local CV | Public LB |
| --- | --- | ---: | ---: | ---: |
| 01 | Kit ExtraTrees baseline | 3,888 | 0.775 ¹ | 0.7866 |
| 02 | Human-state risk features, ExtraTrees | 3,888 | 0.7999 | 0.8075 |
| 03 | ET + per-target HGB + aux MLP blend, risk + intent features | 9,072 | 0.8098 | 0.8154 |
| 04 | Same blend | 23,727 | 0.8139 | **0.8224** |

¹ cross-seed check (train on 3,024 new-seed episodes, score on the reference 864). Public LB has run
0.006–0.012 above local CV, so candidates are ranked locally.

## Approach

1. **Data.** Independent training episodes generated with the organisers' Habitat simulator kit
   (`Phase1TrainGenerator`, not redistributed here) on AWS GPU instances, each with its own seed,
   workspace and ledger. Test data is used for inference only.
2. **Perception (`human_state`, `human_detector_cv`, `refine_human`).** Each frame is cut into a
   48 × 64 grid of 4 × 4 patches with appearance, back-projected geometry and a multi-frame
   z-buffered background residual. A gradient-boosting patch classifier, trained on the training-only
   human masks, finds the person (OOF patch AP 0.998, frame IoU 0.94). A per-frame correction learned
   from the detected region's shape moves the visible surface to the body root (OOF median position
   error 0.023 m).
3. **Target-shaped features (`risk_features`, `intent_features`).** These mirror the label
   definition: the robot holds its heading at forward / 0.35 × / zero speed after one pending tick,
   and evaluation stops at goal arrival. From them come the closest approach to the person under
   constant-velocity and stationary extrapolation at 1/2/3 s, crossing time, position and per-action
   time gap at the robot's path line, approach speed, start/stop behaviour, and corridor obstacle
   clearance. A robust, visibility-weighted velocity fit sits underneath.
4. **Risk models (`cv_risk_models`, `nn_model`).** ExtraTrees, per-target HistGradientBoosting and an
   MLP on the aux vector (telemetry + features, left-right mirror augmentation, 5 seeds), averaged with
   equal weights. A least-squares projection keeps each action's horizons non-decreasing.
   `nn_model` also contains a spatio-temporal CNN over the patch grid. It runs on CPU, CUDA or
   **ROCm** (AMD GPUs appear as `torch.cuda`); it does not yet beat the features at this data size.

Validation uses deterministic 3-fold splits balanced within scene × avatar × encounter family. Every
stage that feeds another is out-of-fold (the detector and the root correction never see the episodes
they predict).

## Repository layout

| Path | Purpose |
| --- | --- |
| `competition/evaluate.py` | Exact metric and CSV validation (`python -m competition.evaluate --labels … --predictions …`) |
| `competition/folds.py` | Deterministic grouped folds |
| `competition/combine.py` | Combines generated batches into one view (symlinks) with ledger-derived metadata |
| `competition/ledger_to_train.py` | Builds Train.csv from generation ledgers for partial runs, with SHA-256 checks |
| `competition/cv_baseline.py` | OOF evaluation of the kit baseline; baseline feature cache |
| `competition/human_detector_cv.py` | Streaming OOF patch detector (memory-mapped probabilities) |
| `competition/refine_human.py` | Learned surface-to-root correction; position/velocity error report |
| `competition/cv_human_model.py` | Risk features from OOF perception; baseline vs human features |
| `competition/cv_risk_models.py` | Intent features, ET/HGB comparison, monotone projection |
| `competition/tensor_cache.py`, `competition/nn_model.py` | Tensors and PyTorch models (MLP / CNN) |
| `competition/predict.py` | Fits on all training data and writes a validated submission (`baseline`, `human`, `blend`) |
| `scripts/pilot_userdata.sh` | Unattended EC2 generation run: setup → smoke test → generation, S3 sync, hard time cap |
| `localsim/setup.sh` | Local install of the simulator environment (Python 3.9, Habitat 0.3.3) |
| `docs/PILOT_RUNBOOK.md` | Cloud runs: proposals, approvals, launch records, costs, deviations |
| `artifacts/` | Fold manifest, metrics per stage, batch ledger and provenance |
| `tests/` | `python -m unittest discover -s tests` (36 tests; numpy/torch tests skip if absent) |

Not tracked: competition data and the organiser kit (download from Zindi), generated episodes
(`data/`), caches, model outputs and submissions.

## Reproducing

**Environments.** The simulator needs Linux x86-64 with an NVIDIA EGL device (`localsim/setup.sh`
installs it; CPU Mesa EGL is not supported by this habitat-sim build). Modelling uses Python 3.12 with
the kit's `requirements-baseline.txt` plus `torch`:

```bash
uv venv -p 3.12 localsim/baseline
uv pip install -p localsim/baseline/bin/python -r Phase1TrainGenerator/requirements-baseline.txt
uv pip install -p localsim/baseline/bin/python torch   # CPU, CUDA or ROCm build
PY=localsim/baseline/bin/python
```

**Training data** (record in `docs/PILOT_RUNBOOK.md` and `artifacts/batch_series_ledger.csv`):

| Batch | Seed | `--per-cell` | Episodes |
| --- | --- | ---: | ---: |
| reference | `20261107-train-v1` | 4 | 864 (bit-identical labels to the organisers' Train.csv) |
| extra001 | `amdchallenge-extra-001` | 14 | 3,024 |
| extra002, 003, 005 | `amdchallenge-extra-002/-003/-005` | 24 | 5,184 each |
| extra004 | `amdchallenge-extra-004` | 24 | 4,287 (worker 0 stopped on a generator route error; built with `ledger_to_train`) |

Each batch is `simulator/generate.py --seed <seed> --per-cell <n> --futures 64 --workers 3` in a
fresh workspace (see `scripts/pilot_userdata.sh`), then `finalize.py` (or `ledger_to_train`).

**Pipeline** (as run for the 23,727-episode model):

```bash
$PY -m competition.combine --sources data/reference/generated data/extra00{1,2,3,4,5}/generated --output data/combined24k
$PY -m competition.folds --train data/combined24k/Train.csv --metadata data/combined24k/metadata.csv --output data/combined24k/folds3.csv --seed 41 --folds 3
$PY -m competition.cv_baseline   --train data/combined24k/Train.csv --folds data/combined24k/folds3.csv --kit Phase1TrainGenerator --output outputs/c24k/baseline
$PY -m competition.human_detector_cv --data data/combined24k --folds data/combined24k/folds3.csv --output data/cache/c24k --pos-rate 0.5 --train-fraction 0.08
$PY -m competition.refine_human  --data data/combined24k --folds data/combined24k/folds3.csv --human data/cache/c24k/oof_human.npz --output data/cache/c24k/oof_human_learned.npz
$PY -m competition.cv_human_model --data data/combined24k --folds data/combined24k/folds3.csv --baseline-cache outputs/c24k/baseline/features_cache.npz --human data/cache/c24k/oof_human_learned.npz --kit Phase1TrainGenerator --output outputs/c24k/human
$PY -m competition.cv_risk_models --data data/combined24k --folds data/combined24k/folds3.csv --risk-cache outputs/c24k/human/risk_features.npz --refined data/cache/c24k/oof_human_learned.npz --kit Phase1TrainGenerator --output outputs/c24k/risk_models
$PY -m competition.tensor_cache  --data data/combined24k --human data/cache/c24k/oof_human.npz --risk-cache outputs/c24k/human/risk_features.npz --intent outputs/c24k/risk_models/intent_features.npz --output data/cache/c24k/tensors
$PY -m competition.predict blend --train data/combined24k/Train.csv --baseline-cache outputs/c24k/baseline/features_cache.npz \
    --refined data/cache/c24k/oof_human_learned.npz --risk-cache outputs/c24k/human/risk_features.npz \
    --intent outputs/c24k/risk_models/intent_features.npz --cache data/cache/c24k/tensors \
    --test Test.csv --sample SampleSubmission.csv --kit Phase1TrainGenerator --train-fraction 0.08 \
    --output submissions/04_blend_et_hgb_mlp_23727.csv
```

The full pipeline takes about 4.5 h on a 4-core laptop (2.9 GB peak RSS), plus about 40 min for `predict blend`. All seeds are fixed;
ExtraTrees with `n_jobs=4` reproduces to about 1e-12 (thread summation order).

## Costs and compliance

- Cloud spend to date ≈ USD 9 of a USD 50 project ceiling (generation only), tracked in the runbook.
- Open-source packages only; no AutoML; probabilities are neither rounded nor thresholded.
- Phase 2 eligibility needs AMD hardware or software in the solution: the PyTorch models are written
  for ROCm, and training on AMD Developer Cloud is planned.
