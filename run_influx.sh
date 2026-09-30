#!/usr/bin/env bash
# C13: one-sided wall influx (x_min, Dirichlet, D = 30) under a non-spatial action.
# Same ICs, reward and budget as C12 (run_threshold.sh); only the actuator differs.
# Usage: ./run_influx.sh "<obs modes...>" [random]
set -euo pipefail
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_ROOT"
export PYTHONPATH="${PROJECT_ROOT}:${PROJECT_ROOT}/custom_modules/physigym/physigym/envs:${PYTHONPATH:-}"
export PHYSIGYM_QUIET=1
PYTHON="${PYTHON:-${PROJECT_ROOT}/.venv/bin/python}"

read -r -a OBS_MODES <<< "$1"
DO_RANDOM="${2:-}"
SEEDS=(1 2 3 4 5)
W_CELL=0.3
W_DOSE=0.3
W_SMOOTH=0.0
COMMON=(--action_mode full --w_cell ${W_CELL} --w_dose ${W_DOSE} --w_smooth ${W_SMOOTH}
        --action_repeat 6 --delta_x 0.25 --delta_y 0.25 --delta_radius 0.03
        --max_time_episode 7200 --total_timesteps 100000 --wandb true
        --threshold_min 0.45 --threshold_max 0.85 --matched_ic true
        --influx true --drug_D 30)
TAG="influx_D30_thr0.45-0.85_matched_w_cell=${W_CELL}_w_dose=${W_DOSE}"

for seed in "${SEEDS[@]}"; do
  for obs in "${OBS_MODES[@]}"; do
    echo "=== $(date '+%F %T') SAC seed=${seed} obs=${obs}"
    "$PYTHON" custom_modules/physigym/physigym/envs/run.py --seed "${seed}" \
      --observation_mode "${obs}" "${COMMON[@]}" --name "SAC_${obs}_${TAG}_seed${seed}" || echo "!!! failed: ${obs} seed ${seed}"
  done
done

if [[ "$DO_RANDOM" == "random" ]]; then
  for seed in "${SEEDS[@]}"; do
    echo "=== $(date '+%F %T') RANDOM seed=${seed}"
    "$PYTHON" custom_modules/physigym/physigym/envs/run.py --mode random --seed "${seed}" \
      --observation_mode scalars_cells "${COMMON[@]}" --name "random_baseline_${TAG}_seed${seed}" || echo "!!! failed: random seed ${seed}"
  done
fi
echo "=== $(date '+%F %T') done"
