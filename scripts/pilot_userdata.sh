#!/bin/bash
# EC2 user-data for the AMD challenge generation pilot. See docs/PILOT_RUNBOOK.md.
# Unattended: setup -> EGL smoke test (2 episodes) -> generation run (3 workers) with seed/per-cell set at launch.
# Hard runtime cap: the instance powers off (and, with shutdown behaviour = terminate, is deleted)
# after CAP_MIN minutes. Progress is synced to S3 every SYNC_SEC seconds so it survives Spot loss.
set -uo pipefail

BUCKET="__BUCKET__"          # replaced at launch, e.g. amdchallenge-<account>-use1
RUN_ID="__RUN_ID__"          # replaced at launch, e.g. pilot-20261123
CAP_MIN="__CAP_MIN__"        # hard cap, minutes (pilot: 600)
SEED="__SEED__"              # reference recipe: 20261107-train-v1
PER_CELL="__PER_CELL__"      # reference: 4  -> 24*PER_CELL*9 episodes
EXPECTED="__EXPECTED__"      # reference: 864
SYNC_SEC=300
GRACE_MIN=10                 # stop workers and do a final sync this long before the cap

case "$BUCKET$RUN_ID$CAP_MIN$SEED$PER_CELL$EXPECTED" in *__*) echo "unfilled placeholder" >&2; shutdown -h now; exit 1;; esac
[ "$EXPECTED" -eq $((24 * PER_CELL * 9)) ] || { echo "EXPECTED != 24*PER_CELL*9" >&2; shutdown -h now; exit 1; }

ROOT=/opt/pilot
S3="s3://${BUCKET}/${RUN_ID}"
mkdir -p "$ROOT"
exec > >(tee -a "$ROOT/pilot.log") 2>&1
T0=$(date +%s)
stamp() { echo "[$(date -u +%FT%TZ) +$(( ($(date +%s)-T0)/60 ))m] $*"; }
sync_up() { aws s3 sync "$ROOT" "$S3/" --only-show-errors --exclude '*/data/*' --exclude 'conda/*' --exclude 'habitat-lab-0.3.3/*' --exclude 'baseline/*' --exclude 'uvbin/*' --exclude 'miniforge.sh' --exclude '*.zip' || true; }
finish() { stamp "FINISH: $1"; echo "$1" > "$ROOT/STATUS"; sync_up; shutdown -h now; exit 0; }

# 1. Hard cap first, before anything can hang.
shutdown -h "+${CAP_MIN}"
stamp "start; cap ${CAP_MIN} min; $(curl -s -H "X-aws-ec2-metadata-token: $(curl -s -X PUT http://169.254.169.254/latest/api/token -H 'X-aws-ec2-metadata-token-ttl-seconds: 300')" http://169.254.169.254/latest/meta-data/instance-type)"
command -v unzip >/dev/null || { apt-get update -qq && apt-get install -y -qq unzip; }
if ! command -v aws >/dev/null; then
  curl -fsSL -o /tmp/awscliv2.zip https://awscli.amazonaws.com/awscli-exe-linux-x86_64.zip \
    && unzip -q /tmp/awscliv2.zip -d /tmp && /tmp/aws/install
fi
stamp "tools: $(aws --version 2>&1)"
( while sleep "$SYNC_SEC"; do sync_up; done ) &

# 2. Kit and environments.
cd "$ROOT"
aws s3 cp "s3://${BUCKET}/kit/Phase1TrainGenerator.zip" . && unzip -q Phase1TrainGenerator.zip -d kit || finish "FAILED kit download"
KIT=$(dirname "$(find "$ROOT/kit" -name generate.py -path '*simulator*' | head -1)")/..
nvidia-smi > "$ROOT/nvidia-smi.txt" 2>&1 || finish "FAILED nvidia-smi"
curl -fsSL -o miniforge.sh https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh \
  && bash miniforge.sh -b -p "$ROOT/conda" || finish "FAILED miniforge"
source "$ROOT/conda/etc/profile.d/conda.sh"
conda env create -q -f "$KIT/simulator/environment.yml" -p "$ROOT/conda/envs/sim" || finish "FAILED conda env"
conda activate "$ROOT/conda/envs/sim"
git clone -q --depth 1 --branch v0.3.3 https://github.com/facebookresearch/habitat-lab.git habitat-lab-0.3.3 \
  && python -m pip install -q -e ./habitat-lab-0.3.3/habitat-lab \
  && python -m pip install -q 'numpy==1.26.4' 'gym==0.23.0' || finish "FAILED habitat-lab"
python -c 'import habitat, habitat_sim; print(habitat.__version__, habitat_sim.__file__)' || finish "FAILED habitat import"
curl -LsSf https://astral.sh/uv/0.13.9/install.sh | env UV_INSTALL_DIR="$ROOT/uvbin" sh \
  && "$ROOT/uvbin/uv" venv -q -p 3.12 "$ROOT/baseline" \
  && "$ROOT/uvbin/uv" pip install -q -p "$ROOT/baseline/bin/python" 'huggingface-hub==1.12.0' || finish "FAILED baseline env"
stamp "SETUP_DONE"

# 3. Assets (into the reference workspace), verified.
REF="$ROOT/ref_ws"; SMOKE="$ROOT/smoke_ws"
cd "$KIT"
"$ROOT/baseline/bin/python" simulator/download_assets.py --workspace "$REF" \
  && "$ROOT/baseline/bin/python" simulator/download_assets.py --workspace "$REF" --verify-only || finish "FAILED assets"
mkdir -p "$SMOKE" && cp -a "$REF/data" "$SMOKE/data"
stamp "ASSETS_DONE"

# 4. Smoke test: separate seed and workspace, 2 episodes.
export HABITAT_SIM_LOG=quiet MAGNUM_LOG=quiet OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python simulator/generate.py --workspace "$SMOKE" --seed amdchallenge-smoke-001 --per-cell 4 --futures 64 --limit 2 > "$ROOT/smoke.log" 2>&1 \
  && python simulator/finalize.py --workspace "$SMOKE" --expected 2 >> "$ROOT/smoke.log" 2>&1 || finish "FAILED smoke (see smoke.log)"
stamp "SMOKE_DONE"
sync_up

# 5. Generation run; resumes from any ledgers already in S3 for this RUN_ID.
aws s3 sync "$S3/ref_ws/" "$REF/" --only-show-errors --exclude 'data/*' || true
pids=()
for w in 0 1 2; do
  python simulator/generate.py --workspace "$REF" --seed "$SEED" --per-cell "$PER_CELL" --futures 64 --workers 3 --worker $w > "$ROOT/worker$w.log" 2>&1 &
  pids+=($!)
done
DEADLINE=$(( T0 + (CAP_MIN - GRACE_MIN) * 60 ))
while :; do
  alive=0; for p in "${pids[@]}"; do kill -0 "$p" 2>/dev/null && alive=1; done
  [ $alive = 0 ] && break
  if [ "$(date +%s)" -ge "$DEADLINE" ]; then
    stamp "deadline reached; stopping workers"; kill "${pids[@]}" 2>/dev/null; sleep 20
    finish "PARTIAL (time cap); resumable from ledgers"
  fi
  sleep 30
done
rc=0; for p in "${pids[@]}"; do wait "$p" || rc=1; done
[ $rc = 0 ] || finish "FAILED worker exit (see worker*.log)"
python simulator/finalize.py --workspace "$REF" --workers 3 --expected "$EXPECTED" > "$ROOT/finalize.log" 2>&1 || finish "FAILED finalize"
finish "COMPLETE $EXPECTED"
