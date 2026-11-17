#!/usr/bin/env bash
# Run ON the workstation, from the vroom tree:  bash deploy_c13.sh <python-venv-bin-dir>
# Backs up the five files, applies the C13 patch, retargets wandb, rebuilds extending,
# then a 2-env smoke run with wandb off that must show drug_1_influx=1 and D=30.
set -euo pipefail
VENV="$1"
mkdir -p ~/c13_patch_backup
cp --parents custom_modules/custom.cpp custom_modules/custom.h \
  custom_modules/extending/physicellmodule.cpp \
  custom_modules/physigym/physigym/envs/run.py \
  custom_modules/physigym/physigym/envs/vectorized.py ~/c13_patch_backup/
git apply ~/c13.patch
sed -i 's/"project": "SAC_ASYNC_TME_UNIFORM_RANDOM_THRESHOLD"/"project": "SAC_ASYNC_TME_INFLUX_RANDOM_THRESHOLD"/' \
  custom_modules/physigym/physigym/envs/run.py
grep -n '"project": "SAC' custom_modules/physigym/physigym/envs/run.py
"$VENV/pip" install --no-deps --force-reinstall custom_modules/extending 2>&1 | tail -1
PYTHONPATH="$PWD:$PWD/custom_modules/physigym/physigym/envs" PHYSIGYM_QUIET=1 timeout 900 \
  "$VENV/python" custom_modules/physigym/physigym/envs/run.py --seed 1 \
  --observation_mode scalars_cells --action_mode full --w_cell 0.3 --w_dose 0.3 \
  --influx true --drug_D 30 --wandb false --num_envs 2 --total_timesteps 300 \
  --learning_starts 100 --max_time_episode 450 --name c13smoke > c13smoke.log 2>&1 \
  && echo "smoke exit 0" || echo "smoke FAILED, see c13smoke.log"
grep -n "drug_1_influx" config/PhysiCell_settings_env0.xml
grep -A2 'variable name="drug_1"' config/PhysiCell_settings_env0.xml | grep diffusion
