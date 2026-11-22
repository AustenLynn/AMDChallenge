# AMD Challenge planning notes

Updated: 2026-11-16. This is a planning record; no cloud resources have been launched.

## Confirmed constraints

- Total AWS budget: **USD 50**, replacing the earlier USD 100 plan.
- The user has USD 100 available in AWS but wants this competition to use at most USD 50. Credit consumption counts toward this ceiling, along with any cash charges.
- Include compute, persistent storage, snapshots, networking and other project charges in the budget. Allow for any applicable taxes.
- Use SageMaker when it is the cheaper compatible option for the relevant job. The platform choice remains conditional on account eligibility, region, available capacity, current rates and measured runtime.
- This discussion authorizes planning; launching billable resources remains a separate step.

## Proposed allocation

| Work | USD |
| --- | ---: |
| Simulator setup and representative timed pilot | 5 |
| Training-data generation | 20 |
| Model experiments and final inference | 10 |
| Storage and networking | 5 |
| Unallocated reserve, including reruns and applicable taxes | 10 |
| Total | **50** |

These are allocations, not measured cost forecasts. Keep planned usage at USD 40 and retain USD 10 as headroom. Reallocate within USD 50 based on pilot results; do not increase the total automatically. If spending approaches the ceiling, stop cloud jobs and continue with the existing data and local tools.

## Platform decision

The generator's documented setup is Linux x86-64, Python 3.9, Habitat-Lab/Sim 0.3.3 and a working NVIDIA/EGL renderer. Model development uses a separate environment. Confirm rendering on any proposed platform with the two-episode setup check before a larger run.

- **EC2:** Initial candidate for generation because the host graphics driver and environment can be configured directly. Evaluate one small GPU instance first.
- **SageMaker AI:** Candidate for managed training if eligible pricing and measured total job cost beat EC2. Managed Spot Training supports checkpoint recovery. A managed GPU notebook and a managed training job have different pricing; compare the exact service mode.
- **Local CPU:** Use for CSV analysis, evaluation, cached-feature tree models and other experiments that fit the available memory.

Published planning references checked on 2026-11-16:

| Service mode | Example instance | Published hourly example |
| --- | --- | ---: |
| EC2 On-Demand, us-east-1 | g4dn.xlarge | USD 0.526 |
| SageMaker JupyterLab | ml.g4dn.xlarge | USD 0.7364 |

The EC2 figure is from an AWS April 2026 article. The SageMaker figure is from its pricing-page example. These are not live same-region account quotes and do not establish current managed-training or Spot prices. Before a launch, compare the exact region and service, including startup time, checkpoints, interruptions, storage and transfer costs. Compare EC2 Spot as well as SageMaker Managed Spot; do not assume either wins.

The USD 35 compute allocation would cover approximately 66.5 EC2 hours or 47.5 SageMaker notebook hours at those example rates, before other charges. This does not predict episode counts or model-training throughput.

The advertised SageMaker notebook/training trial allowances list CPU instances; GPU free usage is not assumed. SageMaker Studio Lab is no longer open to new customers, so it is not a baseline resource for this plan.

## Revised experiment scope

The first milestone is detailed in [Local validation and cloud pilot implementation plan](docs/superpowers/plans/2026-11-16-local-validation-and-pilot.md). It is prepared for review; the validation utilities and cloud pilot have not been implemented or run.

1. Prepare the exact leaderboard metric, episode-level validation splits and scripts locally. Keep Test inference-only.
2. Use at most the USD 5 pilot allocation to prove rendering and measure generation cost across representative encounters. Record seconds per accepted episode and disk use. Reassess if setup exhausts this allocation.
3. Aim first for the 864-episode reference recipe using the generator's matching CSV and NPZ files, provided the pilot projects that it fits the data-generation allocation. Preserve the 64-future label recipe and generation provenance. If it does not fit, revise data scope before launching the run.
4. Establish the supplied ExtraTrees baseline and train-derived constant baselines locally. Evaluate nine separate RMSEs and their mean, with encounter-family diagnostics. Keep all frames and annotations from an episode in the same split.
5. Attempt one compact perception-plus-geometry model if baseline analysis and the remaining budget justify it. Training-only human masks and positions may supervise perception; inference uses estimated human state from permitted observation arrays.
6. Generate additional independent episodes, including a fresh-seed validation set, only when cost measurements and local validation justify it. The previous 3,000-10,000 episode expansion is optional, not a commitment under USD 50.
7. Retain a reproducible final model and standalone inference command. Estimate final inference cost before consuming the experiment allocation.

## Cost controls and unresolved account details

- Run one paid compute instance or training job at a time. Use per-job runtime limits and scheduled stop actions; budget alerts can be delayed.
- Checkpoint to persistent storage and verify important files before stopping or deleting resources. Local instance storage must not be the only copy.
- Keep cloud storage only as long as needed; retain data and artifacts locally where capacity permits. Stopped compute can still leave billable storage.
- Track cumulative project usage across months, before credits, against USD 50. A monthly alert alone does not enforce this project-wide ceiling.
- Account plan (Free or Paid), region, credit eligibility/expiry and GPU quotas remain unconfirmed. EC2 and SageMaker have separate relevant quotas; access to one does not establish access to the other.
- The AMD hardware/software requirement for Phase 2 still needs an explicit, documented path in the final design. NVIDIA GPU usage alone does not establish that requirement. No additional sponsor credits are assumed.

## Account check (2026-11-22, read-only, us-east-1)

- CLI 2.42.1, signed in with `aws login`. The sign-in is the account root user; an IAM identity is preferable for routine work.
- EC2 G/VT vCPU quota is **0** for both On-Demand and Spot, so no g4dn instance can launch until a quota increase (4 vCPUs) is approved.
- SageMaker quota is 1 for each of: ml.g4dn.xlarge training job, ml.g4dn.xlarge spot training, ml.g5.xlarge training job, ml.g5.xlarge spot training. It is 0 for g4dn notebook, Studio and processing use, and 1 for Studio JupyterLab/CodeEditor on ml.g5.xlarge.
- EC2 Spot g4dn.xlarge, Linux: USD 0.198 (us-east-1a) to USD 0.255 (us-east-1c) per hour. Spot g5.xlarge: USD 0.73–0.89 per hour.
- No EC2 instances, EBS volumes or SageMaker notebooks exist. The existing budgets (`evamed-monthly-usage-25`, USD 25; `evamed-post-credit-charges`, USD 1) belong to another project; nothing tracks this project's USD 50 ceiling yet.
- **Created 2026-11-22**, all tagged `Project=amdchallenge`:
  - Budget `amdchallenge-total-50`: USD 50 over a custom period from 2026-11-01 to 2027-11-01. It counts usage before credits and includes tax. Email alerts fire when actual spend passes 20/50/80/100%. It covers the whole account, so the evamed project's spend (about USD 2 a month, USD 1.80 so far) is included, which errs toward alerting early. The forecast alert was removed because evamed's background spend made it meaningless.
  - IAM user `amdchallenge-dev` for day-to-day work: `ReadOnlyAccess`, `SignInLocalDevelopmentAccess` and the customer-managed policy `amdchallenge-compute`. That policy allows launching only g4dn.xlarge or t3.micro/small/medium in us-east-1, and starting, stopping and terminating instances. It also allows full access to buckets named `amdchallenge-*`, SageMaker training jobs on ml.g4dn.xlarge or ml.m5.large only, passing `amdchallenge-*` roles, and SSM sessions. It cannot create IAM users or policies. Console access must be enabled by root.
  - Role and instance profile `amdchallenge-ec2`: `AmazonSSMManagedInstanceCore` plus read/write on `amdchallenge-*` buckets.
  - Quota request: EC2 "All G and VT Spot Instance Requests" to 4 vCPUs (request ID a5aa3090613e4dbf8831b3ba2137c9f03D0Mi1wH), **approved 2026-11-22; quota now 4**. On-Demand G/VT stays at 0.
- Credits: expire in 2027 (user-reported 2026-11-22). Which services they cover is not yet recorded. Account plan still unchecked. Cost Explorer API calls are billed per request, so check these in the Billing console.

## Pilot result (2026-11-22)

The pilot reproduced the full 864-episode reference set exactly in about 37 min, for about USD 0.15 (details in docs/PILOT_RUNBOOK.md). The baseline OOF score is 0.7635 against 0.7300 for the constant. Generation is far cheaper than allocated: roughly USD 0.20 per 1,000 episodes. Additional independent episodes (new seeds, new workspaces, their own folds and metadata from their ledgers) are now the cheapest lever, and the next decision is how many to generate.

## References

- [Competition rules and evaluation](https://zindi.world/competitions/amd-global-physical-ai-safety-challenge)
- [Local simulator setup](Phase1TrainGenerator/simulator/README.md)
- [Local data specification](Phase1TrainGenerator/DataDescription.md)
- [AWS EC2 pricing example, April 2026](https://aws.amazon.com/cn/blogs/china/florence-2-deploy-inferentia2-guide/)
- [SageMaker AI pricing and trial allowances](https://aws.amazon.com/sagemaker/ai/pricing/)
- [SageMaker Managed Spot Training](https://docs.aws.amazon.com/sagemaker/latest/dg/model-managed-spot-training.html)
- [EC2 Spot pricing](https://aws.amazon.com/ec2/spot/pricing/)
- [Studio Lab availability](https://docs.aws.amazon.com/sagemaker/latest/dg/studio-lab-overview.html)
- [AWS account plans](https://docs.aws.amazon.com/awsaccountbilling/latest/aboutv2/free-tier-plans.html)
- [EC2 instance quotas](https://docs.aws.amazon.com/ec2/latest/instancetypes/ec2-instance-quotas.html)
- [AWS budget notification delays](https://docs.aws.amazon.com/cost-management/latest/userguide/budgets-best-practices.html)
