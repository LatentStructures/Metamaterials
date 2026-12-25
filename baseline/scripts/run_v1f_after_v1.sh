#!/usr/bin/env bash
# Wait for the v1 overnight pipeline to finish, then launch the v1f matched run.
set -uo pipefail
export MAMBA_ROOT_PREFIX="${MAMBA_ROOT_PREFIX:-$PWD/.mamba}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

LOGDIR="runs/_pipeline_chained"
mkdir -p "$LOGDIR"
LOG="$LOGDIR/chain.log"

log() { printf '[%s] %s\n' "$(date '+%F %T')" "$*" | tee -a "$LOG"; }

log "waiting for v1 pipeline (runs/_pipeline/markers/summary.done)..."
while [[ ! -f runs/_pipeline/markers/summary.done ]]; do
  sleep 60
done
log "v1 pipeline finished; starting v1f matched arms"

# Give a moment for GPU to be free
sleep 30

baseline/scripts/run_matched_arms.sh \
  --train-config configs/train_baseline_v1f.yaml \
  --dataset-dir data/v1f \
  --run-on runs/final_v1f_physics_on \
  --run-off runs/final_v1f_physics_off \
  --arm-on v1f_physics_on \
  --arm-off v1f_physics_off \
  --out-root outputs/final_acceptance_v1f \
  --ema-root outputs/ema_validation_v1f \
  >"$LOGDIR/v1f.log" 2>&1

log "v1f pipeline exited with code $?"

# Evidence pack for v1f (if available)
if [[ -d outputs/final_acceptance_v1f/evaluate_v1f_physics_on ]]; then
  log "generating v1f evidence pack"
  micromamba run -n metamaterials python -m src.evidence \
    --samples-dir outputs/final_acceptance_v1f/v1f_physics_on \
    --eval-dir outputs/final_acceptance_v1f/evaluate_v1f_physics_on \
    --dataset data/v1f/manifest.parquet \
    --export-dir outputs/export 2>/dev/null \
    --out-dir outputs/final_acceptance_v1f/evidence \
    >>"$LOGDIR/v1f.log" 2>&1 || log "evidence generation skipped/failed (non-fatal)"
fi

log "CHAIN FINISHED"
