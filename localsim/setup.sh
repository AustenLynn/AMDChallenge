#!/bin/bash
# Local dry run of the pilot environment setup (no GPU). Mirrors scripts/pilot_userdata.sh steps 2-3.
set -euo pipefail
cd "$(dirname "$0")"
L=$PWD; KIT=/home/maik/AMDChallenge/Phase1TrainGenerator
t() { echo "[$(date +%T)] $*"; }
t start
[ -x conda/bin/conda ] || { curl -fsSL -o miniforge.sh https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh; bash miniforge.sh -b -p "$L/conda"; }
source conda/etc/profile.d/conda.sh
t miniforge-ok
[ -d conda/envs/sim ] || conda env create -q -f "$KIT/simulator/environment.yml" -p "$L/conda/envs/sim"
conda activate "$L/conda/envs/sim"
t conda-env-ok
[ -d habitat-lab-0.3.3 ] || git clone -q --depth 1 --branch v0.3.3 https://github.com/facebookresearch/habitat-lab.git habitat-lab-0.3.3
python -m pip install -q -e ./habitat-lab-0.3.3/habitat-lab
python -m pip install -q 'numpy==1.26.4' 'gym==0.23.0'
python -c 'import habitat, habitat_sim; print("IMPORT_OK", habitat.__version__, habitat_sim.__version__)'
t habitat-ok
[ -x baseline/bin/python ] || uv venv -q -p 3.12 baseline
uv pip install -q -p baseline/bin/python 'huggingface-hub==1.12.0'
t baseline-ok
cd "$KIT"
"$L/baseline/bin/python" simulator/download_assets.py --workspace "$L/ws"
"$L/baseline/bin/python" simulator/download_assets.py --workspace "$L/ws" --verify-only
t ASSETS_OK
du -sh "$L/conda" "$L/ws/data"
