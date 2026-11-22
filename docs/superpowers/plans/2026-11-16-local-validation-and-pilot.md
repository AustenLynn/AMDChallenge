# Local Validation and Cloud Pilot Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Prepare correct local evaluation and reproducible validation folds, then a concrete cloud pilot with an allocation of USD 5 within the USD 50 total budget.

**Architecture:** Keep the supplied generator and baseline as reference code. Add small, standard-library Python utilities for scoring and splitting reference training episodes. Document the cloud pilot separately so account checks and a cost estimate precede billable work.

**Tech Stack:** Python standard library and unittest locally; the kit's Python 3.9 Habitat environment and separate Python 3.12 baseline environment when available.

**Spec:** [Planning notes](../../../PLANNING_NOTES.md). This plan implements the initial preparation and pilot only; model development and larger generation runs follow the pilot's measurements.

## Global Constraints

- Total AWS budget: **USD 50**, replacing the earlier USD 100 plan.
- Use at most the USD 5 pilot allocation to prove rendering and measure generation cost across representative encounters. Record seconds per accepted episode and disk use. Reassess if setup exhausts this allocation.
- Run one paid compute instance or training job at a time. Use per-job runtime limits and scheduled stop actions; budget alerts can be delayed.
- Keep Test inference-only. Utilities in this milestone consume reference Train.csv and TrainMetadata.csv, or synthetic test fixtures, never TestInputs.
- Score is 1 minus the mean of the nine per-column RMSEs. Do not substitute pooled RMSE or round predictions to the 1/64 target grid.
- Use the nine target columns in the order documented in Phase1TrainGenerator/DataDescription.md.
- Record assistant-selected defaults as proposals: three validation folds and seed 41.

## Current Environment

The workspace exposes Python 3.14.4, four logical CPUs and approximately 7 GiB RAM. NumPy, pandas, scikit-learn, pytest, conda, mamba, uv, AWS CLI and git were not found. The initial utilities therefore require no third-party dependencies. Running the supplied model later requires its documented environment; that environment has not been prepared.

Reference labels and metadata are present; matching training observations still need generation. The generator's finalize.py writes Train.csv but does not write TrainMetadata.csv. Reference metadata can be joined only when IDs match the reference recipe. Independently generated episodes require metadata derived from their own generation ledgers.

## File Structure

- `competition/__init__.py`: package marker.
- `competition/evaluate.py`: target schema, CSV validation and exact scoring CLI.
- `competition/folds.py`: deterministic training-only fold assignment CLI.
- `tests/test_evaluate.py`, `tests/test_folds.py`: standard-library unittest coverage.
- `docs/PILOT_RUNBOOK.md`: account readiness, launch proposal, runtime limits and pilot acceptance criteria.
- `artifacts/reference_folds.csv`: generated ID-to-fold manifest; never a model input.

## Review Focus

- Unequal target errors must expose an accidental pooled-RMSE implementation (Task 1).
- Reordered, missing or duplicated IDs must not silently misalign labels and predictions (Task 1).
- NaN, infinity and out-of-range probabilities must fail clearly; nonmonotone horizons must be scored as submitted (Task 1).
- CSV row order must not change fold assignments; metadata mismatches must fail clearly (Task 2).
- A two-episode smoke test or an incomplete generation run must not be mistaken for a representative throughput benchmark (Task 3).

---

### Task 1: Exact Evaluation

**Files:** Create `competition/__init__.py`, `competition/evaluate.py`, `tests/test_evaluate.py`.

**Interfaces:** Define `TARGETS: tuple[str, ...]`, `read_labels(path: Path) -> dict[str, tuple[float, ...]]`, and `score_csv(labels_path: Path, predictions_path: Path) -> dict`. The score result contains `rows`, `rmse_by_target`, `mean_rmse` and `score`.

- [x] Write unittest cases for perfect predictions; a zero-label row whose only nonzero prediction is `risk_forward_3s=1` (mean RMSE 1/9, score 8/9); shuffled IDs; duplicate/missing/extra IDs; empty input; missing target columns; NaN/infinity/out-of-range values; and finite nonmonotone predictions that must be scored without projection.
- [x] Run `python3 -m unittest discover -s tests -p 'test_evaluate.py' -v`; confirm the new tests fail because the implementation is absent.
- [x] Implement the interfaces using csv and math. Labels may include sequence_path. Predictions require ID and the nine named targets. Align by unique nonempty ID and require identical ID sets. Validate finite values in [0,1], then calculate one RMSE per target and their unweighted mean.
- [x] Expose `python3 -m competition.evaluate --labels PATH --predictions PATH`; write the result as JSON to stdout and errors to stderr with a nonzero exit code.
- [x] Run the task tests and a temporary synthetic CSV invocation; confirm the exact 8/9 example. Do not use Test data as a fixture.

### Task 2: Reproducible Reference Folds

**Files:** Create `competition/folds.py`, `tests/test_folds.py`; generate `artifacts/reference_folds.csv`.

**Interfaces:** Consume `read_labels` from Task 1. Define `assign_folds(train_path: Path, metadata_path: Path, seed: int = 41, n_folds: int = 3) -> dict[str, int]`. Output IDs map to fold integers 0 through n_folds-1.

- [x] Write unittest cases asserting deterministic assignments after shuffling both CSVs; complete/disjoint ID coverage; balanced assignments within each scene/avatar/family group (counts differ by at most one); rejection of duplicate/mismatched IDs; and rejection of groups smaller than n_folds with an explanation that the sample is too small for this validation scheme.
- [x] Run `python3 -m unittest discover -s tests -p 'test_folds.py' -v`; confirm the intended missing-implementation failures.
- [x] Implement grouping by metadata scene, avatar and family. Within each group, order IDs by SHA-256 of seed, group and ID, using unambiguous JSON serialization; assign round-robin folds with a group-specific hashed starting offset. Require exact ID agreement with Train.csv. Metadata is used only for partitioning and diagnostics.
- [x] Expose `python3 -m competition.folds --train Train.csv --metadata TrainMetadata.csv --output artifacts/reference_folds.csv --seed 41 --folds 3`; output ID,fold sorted by ID and a summary of counts.
- [x] Run both unittest modules, then generate the reference manifest. Verify 864 unique IDs, each appearing once, with all three folds populated. The two-row smoke set is intentionally unsuitable for this step.

### Task 3: Reviewable Cloud Pilot

**Files:** Create `docs/PILOT_RUNBOOK.md`.

**Interfaces:** Consumes the USD 50 budget and USD 5 pilot allocation from PLANNING_NOTES.md. Produces an account-specific launch proposal and, after authorization and execution, a pilot report containing service/mode, region, instance, exact rate, runtime, billed-cost estimate, completed episode count, represented families, disk use and rendering/parity outcomes.

- [ ] Record the user's account plan, selected region, eligible credits and expiry, and relevant GPU quota. An EC2 g4dn.xlarge requires four G/VT On-Demand vCPUs; SageMaker uses its own service/mode-specific quotas. A missing quota is an access issue, not permission to choose a more expensive service.
- [ ] Compare the exact proposed EC2 or SageMaker mode at current account/region prices. Include initialization, persistent storage and networking. Keep the comparison to compatible options; verify EGL graphics access rather than assuming a CUDA-capable runtime suffices.
- [ ] Prepare a concrete proposal with one instance/job, image/environment, storage size, expected charge and runtime limit derived from the remaining pilot allocation after overhead. Require cloud launch authorization at that concrete stage; planning approval is not a billable-resource launch request.
- [ ] Document the kit's asset verification and two-episode smoke commands in a new workspace with a recorded seed, 64 futures and one worker. Finalize with `--expected 2` only after successful generation. Verify array shapes, matching paths, finite data, monotone training targets and reported native-rollout parity checks.
- [ ] Document a separate timed generation sample across multiple scene/avatar/family combinations within the remaining pilot allocation. A `--limit 2` run samples the beginning of the generator's fixed cell order; it is only an installation check. If the time cap prevents broad coverage, record that limitation instead of projecting a confident full-dataset cost.
- [ ] Project reference-generation cost from measured accepted-episode throughput, retaining setup and parity-check overhead. Proceed to a larger run only if the projection fits the USD 20 generation allocation and the project-wide USD 50 ceiling.
- [ ] Manually review the runbook against failure cases: unavailable GPU quota; credits that do not apply; rendering failure; runtime expiry; interrupted/incomplete shards; and loss of ephemeral storage. Each must end with preserved evidence, a bounded job and no automatic extra spending.

## Progress (2026-11-21)

- Tasks 1 and 2 are done. All 15 unittest cases pass (`python3 -m unittest discover -s tests -v`). The tests were written alongside the implementation, not run first against a missing implementation.
- `artifacts/reference_folds.csv`: 864 unique IDs matching Train.csv. Fold sizes are 291/282/291 and every scene/avatar/family group is balanced to within one. Regenerating it gives a byte-identical file.
- Out-of-fold constant baseline (train-fold target means): mean RMSE 0.2700, score 0.7300.
- Task 3: the account was checked and the budget, IAM user/role and Spot GPU quota request (Support case 179536393700944) were created on 2026-11-22. `docs/PILOT_RUNBOOK.md` and `scripts/pilot_userdata.sh` hold the concrete proposal (10 h cap, ≤ USD 3.55). The launch is waiting on quota approval, the credits check and the user's go-ahead.

## Completion and Handoff

Local readiness means the scorer tests pass, the reference fold manifest covers all 864 IDs, and the pilot proposal has a cost and runtime bound. It does not mean training observations or a trained model already exist.

Once the full reference data is generated, use its own generated Train.csv with the corresponding NPZ files. Join reference folds only after verifying ID agreement. Adapt the supplied CPU baseline to those folds, record out-of-fold predictions with IDs and the exact metric, then compare with constant predictions fitted only on each training fold.

No git commit is required in this workspace while git is unavailable. If version control is introduced later, keep datasets, model weights, cloud credentials and generated observations out of the source repository.

Execution method has not been selected. Inline execution is the suggested fit for these few closely related utilities; implementing the plan is a separate next step from preparing it.

## Plan Self-Review

- Initial scope is mapped to exact files and interfaces; larger model work remains outside this milestone.
- Review Focus cases are assigned to tests or explicit pilot review steps.
- The downloaded reference metadata is not incorrectly assumed to exist in a generated workspace.
- Costs are allocations and example rates, not measured generation forecasts.
- No free GPU availability, driver compatibility, account access or quota approval is assumed.
