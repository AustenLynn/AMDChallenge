# Generation Pilot Runbook

Prepared 2026-11-22. Status: **proposal; not launched**. Launching needs (a) the Spot GPU quota approval and (b) the user's explicit go-ahead for the specific launch below.

## Account readiness (checked 2026-11-22)

| Item | State |
| --- | --- |
| Region | us-east-1 |
| Identity | `aws login` works. Root is currently signed in; switch to IAM user `amdchallenge-dev` before launch. |
| EC2 Spot G/VT quota | **4 vCPU, approved 2026-11-22** (case 179536393700944 closed) |
| EC2 On-Demand G/VT quota | 0 vCPU (not requested) |
| SageMaker ml.g4dn.xlarge training / spot training | 1 / 1, usable as fallback (custom container with EGL needed) |
| Budget | `amdchallenge-total-50`: USD 50, credits not netted, actual-spend alerts at 20/50/80/100% |
| Credits and expiry | Expire in 2027 (user-reported) |
| Roles | `amdchallenge-ec2` instance profile (SSM and S3 `amdchallenge-*`) |

## Proposal

**One** EC2 Spot instance, unattended, driven by `scripts/pilot_userdata.sh`. No SSH key and no inbound ports. Logs, ledgers and outputs go to S3.

| Setting | Value |
| --- | --- |
| Instance | g4dn.xlarge (4 vCPU, 16 GiB, 1× T4), Spot, one-time request, max price USD 0.30/h |
| AZ | us-east-1a (7-day Spot range USD 0.197–0.214/h); us-east-1f as fallback |
| AMI | Deep Learning Base OSS Nvidia Driver GPU AMI (Ubuntu 22.04), resolved at launch from SSM `/aws/service/deeplearning/ami/x86_64/base-oss-nvidia-driver-gpu-ubuntu-22.04/latest/ami-id` (2026-11-22: ami-0a654363d2b9a01db) |
| Disk | 100 GB gp3 root, delete on termination |
| Shutdown behaviour | `terminate`; the in-instance `shutdown -h +600` therefore deletes the instance and disk |
| Hard runtime cap | **600 min** (10 h), with a final S3 sync 10 min before the cap |
| Storage | S3 bucket `amdchallenge-<account>-use1`, holding the kit zip and run outputs (excluding assets/conda) |
| Tags | `Project=amdchallenge` on instance, volume and bucket |

### What the script does

1. Arms the 10 h shutdown, then starts an S3 sync every 5 min.
2. Installs Miniforge, the pinned `environment.yml`, habitat-lab v0.3.3, and a uv-managed Python 3.12 with huggingface-hub 1.12.0 for the asset downloader.
3. Downloads and hash-verifies the 0.28 GB asset allowlist.
4. Smoke test in a separate workspace (seed `amdchallenge-smoke-001`, 2 episodes, `finalize --expected 2`). Any failure here → final sync and terminate.
5. Reference recipe (seed `20261107-train-v1`, per-cell 4, 64 futures, 3 workers), resuming from ledgers already in S3. It finalizes with `--expected 864` only if all three workers exit 0. If the cap arrives first, it stops cleanly as `PARTIAL`.

The status lands in `s3://…/<run>/STATUS`: `COMPLETE 864`, `PARTIAL …`, or `FAILED <step>`.

### Why the pilot is the start of the real run

The generator orders cells scene → avatar → family and shards them by `cell_number % 3`. The three workers therefore cover all 12 families inside the first scene/avatar before moving on. The ledger is resumable, so any accepted episode counts toward the 864. **Limitation:** an early stop covers only the first scene(s)/avatar(s). Throughput for later scenes, e.g. a larger building, may differ, and projections must say so.

## Cost bound

| Component | Rate | 10 h worst case |
| --- | --- | ---: |
| Spot g4dn.xlarge | ≤ USD 0.30/h (max price) | 3.00 |
| gp3 100 GB | USD 0.08/GB-month | 0.11 |
| Public IPv4 | USD 0.005/h | 0.05 |
| S3 (~3 GB for a month) + requests | USD 0.023/GB-month | 0.10 |
| Transfer out (~2–3 GB to local) | within 100 GB/month free allowance; else USD 0.09/GB | 0.27 |
| **Total ceiling** | | **≈ 3.55** (+ tax) |

The expected cost at current Spot prices is about USD 2.30 for a full 10 h. The bound is within the USD 5 pilot allocation, and nothing auto-relaunches. If the 864 recipe completes inside the cap, the run also fulfils the reference-generation step, charged to the USD 20 generation allocation.

## Measurements to record (pilot report)

From `pilot.log`, `smoke.log` and `worker*.log` (each accepted row prints cumulative seconds):
- Setup minutes (to `SETUP_DONE`, `ASSETS_DONE`, `SMOKE_DONE`).
- Accepted episodes per worker, seconds per accepted episode by family and scene.
- Native-rollout parity: generation aborts on any mismatch, so a completed cell means parity held.
- Disk use of `ref_ws/generated`, final status, instance hours and Spot price paid.
- Projection to 864: `remaining episodes × measured s/episode ÷ 3 workers`, plus setup. State which scenes and avatars were sampled.

Local verification after download: run `competition.evaluate` on the generated Train.csv. Check array shapes, finite values and monotone targets, and check ID agreement with the reference `Train.csv` before joining `artifacts/reference_folds.csv`.

## Launch steps (after approval)

1. Create the bucket with public access blocked and the `Project` tag; upload `Phase1TrainGenerator.zip` to `kit/`.
2. Fill `__BUCKET__`/`__RUN_ID__` in a copy of the user-data script.
3. `RunInstances` with the settings above: `InstanceMarketOptions` Spot one-time, MaxPrice 0.30; `InstanceInitiatedShutdownBehavior=terminate`; IAM instance profile `amdchallenge-ec2`; the default VPC subnet in us-east-1a; a security group with no inbound rules.
4. Monitor `s3://…/<run>/pilot.log` and `STATUS`. Confirm the instance is gone at the end (`DescribeInstances` shows `terminated`) and that no volumes remain.

## Failure handling

Every case ends with evidence in S3, a bounded instance and no automatic extra spend.

| Failure | Outcome |
| --- | --- |
| Quota not granted | No launch. Fall back to a SageMaker Spot training job on ml.g4dn.xlarge with a custom image, re-costed first; or ask Support again. No pricier service is chosen automatically. |
| Credits don't apply | The budget counts gross cost anyway; the cap is unchanged. |
| EGL/rendering failure | `FAILED smoke`; terminates within minutes of setup (≈ USD 0.20). |
| Setup hangs | The 10 h `shutdown` still fires; worst case is the full cost bound. |
| Spot interruption | Instance terminated by AWS; ≤ 5 min of work lost; ledgers are in S3. A relaunch is a new approval, and it resumes. |
| Incomplete shards | No finalize; `PARTIAL`. Resume only with identical kit, seed, settings and `--workers 3`. |
| Ephemeral disk lost | Only `data/` and the environments are lost (re-creatable); outputs are synced. |

## Open items before launch

- [x] Quota approval: Spot G/VT 4 vCPU (2026-11-22).
- [x] Credits: expire 2027.
- [ ] Switch to `amdchallenge-dev` (enable console access, `aws login`).
- [ ] Explicit go-ahead for this launch.
- [x] Local dry run (2026-11-22, `localsim/setup.sh`). All setup steps pass in about 3 min: Miniforge 9 s, conda env 48 s, habitat-lab 15 s with `IMPORT_OK 0.3.3 0.3.3`, uv baseline 2 s, assets 97 s with 1,173 files hash-verified (266 MB). The conda env takes 4.1 GB. The smoke test fails as expected without NVIDIA: `WindowlessEglApplication::tryCreateContext(): unable to find CUDA device 0 among 2 EGL devices`. Mesa CPU EGL is not a fallback for this habitat-sim build, so a GPU instance stays necessary.
- AMD Phase 2 path: still undecided (see PLANNING_NOTES.md).

## Launch record

| Field | Value |
| --- | --- |
| Run ID | `pilot-20261122-2034` |
| Instance / Spot request | `i-0edba9615d6ed7cb7` / `sir-atwr33zj` |
| Launched | 2026-11-22 20:35:27 UTC by `amdchallenge-dev`; hard cap ≈ 06:35 UTC 2026-11-23 |
| AZ / Spot price at launch | us-east-1f / USD 0.2185/h (max 0.30). us-east-1a had no g4dn.xlarge capacity (InsufficientInstanceCapacity); nothing was created by that attempt. |
| AMI | ami-0a654363d2b9a01db (DLAMI Base OSS Nvidia, Ubuntu 22.04, 20261113) |
| Bucket / outputs | `s3://amdchallenge-339712712127-use1/pilot-20261122-2034/` |
| Security group | `sg-099843e6f94a04ca1` (no inbound) |

## Pilot report (2026-11-22)

**Outcome: `COMPLETE 864`.** The pilot ran the full reference recipe inside the cap, so it also fulfils the reference-generation step.

| Measure | Value |
| --- | --- |
| Wall time | 20:35:27 launch → 21:11:50 FINISH (≈ 37 min billed incl. boot/shutdown) |
| Setup / assets / smoke | 57 s / 22 s / 17 s (smoke: 12.0 s first episode incl. parity, 3.4 s second) |
| Reference generation | 864 episodes in ≈ 34 min on 3 workers ≈ 25–28 episodes/min; ≈ 9.5 episodes/min/worker. The final large scene was slower. |
| GPU | Tesla T4 (DLAMI driver), EGL rendering worked with no changes |
| Output | 1,735 objects, 1.01 GB (inputs + annotations + ledgers) |
| Estimated cost | ≈ USD 0.15 (0.62 h × USD 0.2185 Spot + gp3 + IPv4); S3 ≈ USD 0.02/month |
| Teardown | Self-shutdown at FINISH; termination and volume deletion verified separately |

**Verification (local):** the same 864 IDs as the reference Train.csv; labels identical in every row (max abs difference 0.0); every NPZ has the documented shapes with finite values; 108/108 native-rollout parity checks with 0 differences.

**Baseline (3-fold, seed 41, `competition.cv_baseline`):**

| Model | Fold 0 | Fold 1 | Fold 2 | OOF score |
| --- | ---: | ---: | ---: | ---: |
| Supplied ExtraTrees features | 0.7653 | 0.7503 | 0.7773 | **0.7635** |
| Train-fold mean constant | 0.7352 | 0.7154 | 0.7413 | 0.7300 |

The forward-action targets carry most of the error (RMSE 0.27/0.38/0.41 for 1/2/3 s). Stop-action targets barely improve over the constant (≈ 0.09–0.13). The hardest families are crossing_left, sustained_crossing and delayed_crossing (mean RMSE ≈ 0.27–0.29). For merging, turning_away and passing the model is no better than the constant.

**Projection:** at the measured rate, 10,000 additional episodes ≈ 6.5 h on one g4dn.xlarge ≈ USD 1.5–2 at current Spot prices. Data volume is no longer budget-limited; disk/S3 use (≈ 1.2 MB per episode) and local feature/training time are the practical limits.

## Proposal: extra batch 1 (≈ 3,000 independent episodes) — not launched

| Setting | Value |
| --- | --- |
| Seed / workspace | `amdchallenge-extra-001`, a fresh workspace under its own run ID (`extra001-<UTC time>`) |
| Size | `--per-cell 14` → 24 × 14 × 9 = **3,024 episodes**, the same scene/avatar/family mix as the reference (× 3.5) |
| Futures / workers | 64 / 3 (same as reference) |
| Instance | Unchanged from the pilot: one g4dn.xlarge Spot, max USD 0.30/h, DLAMI Ubuntu 22.04 (latest at launch), 100 GB gp3, no inbound, `amdchallenge-ec2`. Try us-east-1a, then us-east-1f. |
| Script | `scripts/pilot_userdata.sh` now takes `__SEED__`, `__PER_CELL__`, `__EXPECTED__` and `__CAP_MIN__`. It shuts down immediately if a placeholder is unfilled or EXPECTED ≠ 24·PER_CELL·9. |
| Hard cap | **240 min** (expected ≈ 120 min at the pilot's ≈ 25 episodes/min, so 2× headroom) |
| Expected cost | ≈ 2.1 h × USD 0.22 + disk/IPv4 ≈ **USD 0.50** |
| Worst case | 4 h × USD 0.30 + disk/IPv4 ≈ **USD 1.30**, plus ≈ USD 0.08/month S3 for ≈ 3.6 GB |
| Budget position | Pilot ≈ USD 0.15; this keeps generation spend under USD 1.50 of the USD 20 allocation |

**If the cap is hit:** status `PARTIAL`; ledgers are in S3. A relaunch with the **same run ID, seed and per-cell** resumes; that relaunch needs its own approval.

**After download:**
1. Validate as for the pilot: shapes, finite values, monotone targets, parity, and IDs disjoint from the reference 864.
2. Derive metadata from the ledgers (`cell` = scene/avatar/family; this matched the reference metadata in 864/864 rows), then assign folds with `competition.folds` (seed 41). Each group has ≥ 14 episodes.
3. Evaluate three ways:
   - (a) 3-fold CV within the batch.
   - (b) **Cross-seed check:** train on the 3,024, score on the reference 864. The seeds are independent, which mirrors scoring on unseen Test draws.
   - (c) Final models train on all 3,888.

### Extra batch 1 launch record

| Field | Value |
| --- | --- |
| Run ID | `extra001-20261122-2218` (seed `amdchallenge-extra-001`, per-cell 14, expected 3,024, cap 240 min) |
| Instance / Spot request | `i-0c9272ab916c91ce7` / `sir-9j7r2f3g` |
| Launched | 2026-11-22 22:19:08 UTC by `amdchallenge-dev` in us-east-1a at USD 0.2015/h (max 0.30); cap ≈ 02:19 UTC |
| AMI | ami-0a654363d2b9a01db |
| Outcome | **Spot interruption** at 22:21:57 UTC, 2 min 49 s after launch, just after `SMOKE_DONE`: `Server.SpotInstanceTermination` / `instance-terminated-no-capacity`. No episodes generated; smoke logs kept in S3. Instance terminated 22:28 UTC, 0 volumes left, Spot request closed. Cost: a few cents at most (AWS does not charge for a Spot instance it interrupts within the first hour). |
| Diagnosis | us-east-1a (use1-az1) has a Spot placement score of **1/10** for g4dn.xlarge; us-east-1f (az5), 1b (az2), 1c (az4) and 1d (az6) score 9/10. The earlier InsufficientInstanceCapacity in 1a was the same signal. Prefer us-east-1f for relaunches. |
| Relaunch (r2) | Run ID `extra001-20261122-2218-r2`, same seed/per-cell/cap; `i-0aa16d2e6d5e5ea65` / `sir-1s2g2bnh`, launched 22:54:22 UTC in **us-east-1f** at USD 0.221/h; cap ≈ 02:54 UTC |
| Outcome (r2) | **`COMPLETE 3024`**. SMOKE_DONE 22:56:43, FINISH 01:05:46 UTC (130 min wall, ≈ 2.2 h billed). No interruption in us-east-1f. |
| Throughput | ≈ 23 episodes/min overall. Shards are unequal: 1,008 / 882 / 1,134 episodes for workers 0/1/2, by family multiplier. Worker 0 is the critical path and slows to ≈ 4/min in the large scene. |
| Cost estimate | ≈ USD 0.53 (2.2 h × USD 0.221 Spot + gp3 + IPv4), plus a few cents for the interrupted attempt. S3 now ≈ 4.4 GB ≈ USD 0.10/month. Generation spend so far ≈ USD 0.70. |
| Verification | 3,024 rows, 0 ID overlap with the reference; targets monotone and on the 1/64 grid; all NPZ shapes/finite OK; 108/108 parity checks with 0 differences; family mix exactly 3.5× the reference; target means match the reference (e.g. forward 3 s 0.448 in both). |

## Proposal: extra batches 2–5 (≈ 20,700 episodes), not launched

Goal: data for a neural model and for richer intent features. Measured basis: extra batch 1 generated 3,024 episodes in 128 min on one g4dn.xlarge (us-east-1f, USD 0.221/h).

| Setting | Value |
| --- | --- |
| Runs | 4 sequential runs, **one instance at a time**. Seeds `amdchallenge-extra-002` … `-005`, each in its own run ID and workspace. |
| Size per run | `--per-cell 24` → 216 × 24 = **5,184 episodes** (same scene/avatar/family mix); 20,736 in total |
| Instance | As before: g4dn.xlarge Spot, max USD 0.30/h, DLAMI Ubuntu 22.04, 100 GB gp3, no inbound, `amdchallenge-ec2` |
| AZ | us-east-1f first. Otherwise only an AZ with Spot placement score ≥ 8 at launch time (1b/1c/1d were 9); never us-east-1a (score 1) |
| Expected time per run | ≈ 3.7 h (128 min × 5,184/3,024 + setup) |
| Hard cap per run | **330 min** (≈ 1.5× expected) |
| Expected cost | ≈ USD 0.90 per run, **≈ USD 3.60 total** |
| Worst case | ≈ USD 1.75 per run, ≈ USD 7 total, plus S3 ≈ 24 GB ≈ USD 0.55/month. Transfer to local stays within the 100 GB/month free allowance |
| Budget position | Generation spend so far ≈ USD 0.70; after this ≈ USD 4.30 of the USD 20 generation allocation |
| Local disk | +24 GB (≈ 60 GB free) |

**Authorization requested for the whole series.** I launch the next run only after the previous one is verified and torn down. On a Spot interruption I may relaunch **the same run ID** to resume from its ledgers, at most twice per run, while the series' cumulative estimated cost stays ≤ USD 8. Any other failure, or reaching USD 8, stops the series and comes back for a decision.

**Local processing changes needed:** the detector trains on a fixed episode subset (≈ 6k) to bound memory; risk/intent features stream as today (≈ 0.1 s/episode).

**Approval change (2026-11-25, user, option 1):** Spot placement scores stayed at 1/10 in every us-east-1 and us-east-2 zone from 2026-11-23 to 2026-11-25. The user approved launching in **us-east-1f regardless of score**, with **up to 8 resume relaunches per run** (same run ID), keeping the **USD 8 cap** on the series' cumulative estimated cost and us-east-1 only. Each launch/termination is logged in `data/batch_series_ledger.csv` to track that cap.

**Approval change (2026-11-25, user, option 2):** us-east-1f refused launches for about 2 h (InsufficientInstanceCapacity). Launches may now also go to **us-east-1b, 1c and 1d** (never 1a). All other terms are unchanged: max price USD 0.30/h, 330 min cap per run, up to 8 resume relaunches per run, USD 8 series cap, one instance at a time.

**Approval change (2026-11-26, user): series moves to On-Demand.** The On-Demand G/VT quota in us-east-1 was raised to 4 vCPU (case 179571914100094, applied 20:47 UTC). The remaining work runs on **g4dn.xlarge On-Demand at USD 0.526/h**, one instance at a time: first resume run 1 (`extra002-20261125-1758`, 323/5,184 already in S3), then seeds `-003`, `-004` and `-005`. us-east-1f is preferred, then any us-east-1 AZ except 1a. The 330 min cap per run, no inbound access and terminate-on-shutdown are unchanged. **Series cap raised to USD 12** (expected ≈ USD 8). Launches and ends stay logged in `data/batch_series_ledger.csv`.

**Run 3 deviation (2026-11-27):** `extra004-20261127-0433` (seed `amdchallenge-extra-004`). Worker 0 stopped after 831 episodes with the generator's own `RuntimeError: No indoor native route for medium/passing after fixed candidate budget` at `medium/male_0/passing` index 15. The error is deterministic for this seed, so retrying with the same seed cannot recover it. Workers 1 and 2 completed. Status `FAILED worker exit`, so the kit's finalize was not run. `competition.ledger_to_train` built Train.csv from the ledgers instead: each row's input NPZ was checked against its recorded SHA-256 and its annotation file confirmed present. **4,287 of 5,184 episodes are kept.** The 897 missing are worker 0's remaining cells (families crossing_left/passing/delayed_crossing/late_crossing in the later medium/large scene-avatar cells). On a complete run (`extra003`) the same tool reproduces finalize's Train.csv exactly. Provenance: `data/extra004/generated/ledger_train_provenance.json`.

### Batch series 2–5: outcome (2026-11-27)

| Run ID | Seed | Market / AZ | Hours | Est. USD | Episodes kept |
| --- | --- | --- | ---: | ---: | ---: |
| extra002-20261125-1758 (att. 1) | amdchallenge-extra-002 | Spot / us-east-1d | 0.24 | 0 (interrupted < 1 h) | (323 resumed) |
| extra002-20261125-1758 (att. 2) | amdchallenge-extra-002 | On-Demand / us-east-1f | 3.54 | 1.92 | 5,184 |
| extra003-20261127-0039 | amdchallenge-extra-003 | On-Demand / us-east-1f | 3.80 | 2.06 | 5,184 |
| extra004-20261127-0433 | amdchallenge-extra-004 | On-Demand / us-east-1f | 3.06 | 1.66 | 4,287 (worker 0 generator error) |
| extra005-20261127-0743 | amdchallenge-extra-005 | On-Demand / us-east-1f | 4.17 | 2.26 | 5,184 |
| **Total** | | | | **≈ 7.90** (cap 12) | **19,839** |

All complete runs: 108/108 parity checks with 0 differences; no ID overlap with any earlier batch; targets monotone and on the 1/64 grid; every NPZ has valid shapes and finite values. Every instance was verified terminated with no remaining volumes. Total dataset: 864 + 3,024 + 19,839 = **23,727 episodes**. Generation spend to date ≈ USD 0.85 (pilot + extra 1) + 7.90 ≈ **USD 8.75**. S3 holds ≈ 28 GB (≈ USD 0.65/month); local data ≈ 27 GB.
