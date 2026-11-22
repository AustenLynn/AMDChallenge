# Generation Pilot Runbook

Prepared 2026-11-22. Status: **proposal; not launched**. Launching needs (a) the Spot GPU quota approval and (b) the user's explicit go-ahead for the specific launch below.

## Account readiness (checked 2026-11-22)

| Item | State |
| --- | --- |
| Region | us-east-1 |
| Identity | `aws login` works. Root is currently signed in; switch to IAM user `amdchallenge-dev` before launch. |
| EC2 Spot G/VT quota | 0 vCPU. Increase to 4 requested; AWS Support case 179536393700944 opened. |
| EC2 On-Demand G/VT quota | 0 vCPU (not requested) |
| SageMaker ml.g4dn.xlarge training / spot training | 1 / 1, usable as fallback (custom container with EGL needed) |
| Budget | `amdchallenge-total-50`: USD 50, credits not netted, actual-spend alerts at 20/50/80/100% |
| Credits and expiry | Not yet checked (Billing console → Credits) |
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

- [ ] Quota approval (case 179536393700944).
- [ ] Credits and expiry checked by the user.
- [ ] Switch to `amdchallenge-dev` (enable console access, `aws login`).
- [ ] Explicit go-ahead for this launch.
- [x] Local dry run (2026-11-22, `localsim/setup.sh`). All setup steps pass in about 3 min: Miniforge 9 s, conda env 48 s, habitat-lab 15 s with `IMPORT_OK 0.3.3 0.3.3`, uv baseline 2 s, assets 97 s with 1,173 files hash-verified (266 MB). The conda env takes 4.1 GB. The smoke test fails as expected without NVIDIA: `WindowlessEglApplication::tryCreateContext(): unable to find CUDA device 0 among 2 EGL devices`. Mesa CPU EGL is not a fallback for this habitat-sim build, so a GPU instance stays necessary.
- AMD Phase 2 path: still undecided (see PLANNING_NOTES.md).
