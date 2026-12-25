#!/usr/bin/env bash
# Matched-arm pipeline for a *dataset-level* comparison.
#
# This is the parameterized sibling of scripts/run_overnight.sh. It runs the
# same physics-on / physics-off matched pair on a chosen dataset and evaluates
# both arms on the same acceptance and off-manifold target sets, so the result
# can be compared with the v1 baseline run line by line.
#
# Only the phases that depend on the *dataset* are included here (training,
# EMA selection, acceptance sampling/evaluation, family-and-density validity,
# the satisfiable-subset protocol and the summary). The dataset-independent
# audits (clamp-range FEA subset, duplicate-grid cache equivalence,
# filter-before-FEA timing) and the repo-level gates stay in
# scripts/run_overnight.sh - they do not have to be repeated per dataset.
#
# Usage:
#   baseline/scripts/run_matched_arms.sh \
#       --train-config configs/train_baseline_v1f.yaml \
#       --dataset-dir data/v1f \
#       --run-on runs/final_v1f_physics_on \
#       --run-off runs/final_v1f_physics_off \
#       --arm-on v1f_physics_on --arm-off v1f_physics_off \
#       --out-root outputs/final_acceptance_v1f \
#       --ema-root outputs/ema_validation_v1f \
#       [--resume-on <ckpt>] [--only PHASE] [--deadline HH:MM] [--list]
#
# Every phase writes a marker under runs/_pipeline_matched/markers, so a
# re-run resumes instead of repeating finished work. Logs land in
# runs/_pipeline_matched/logs/. Nothing is staged or committed by this script.
set -uo pipefail

export MAMBA_ROOT_PREFIX="${MAMBA_ROOT_PREFIX:-$PWD/.mamba}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

LOGDIR="runs/_pipeline_matched/logs"
MARKDIR="runs/_pipeline_matched/markers"

TRAIN_CONFIG="configs/train_baseline.yaml"
DATASET_DIR="data"
RUN_ON="runs/final_physics_on"
RUN_OFF="runs/final_physics_off"
ARM_ON="physics_on"
ARM_OFF="physics_off"
OUT_ROOT="outputs/final_acceptance"
EMA_ROOT="outputs/ema_validation"
ACCEPT_TARGETS="data/targets_test_50.csv"
SYNTH_TARGETS="data/targets_synthetic.csv"
# The satisfiability verdict is a property of the *target* and of the physics,
# not of the model's training data: "this target's own reference cell fails
# the wall-thickness rule" can only be decided against a manifest that still
# contains that cell. It is therefore always taken from the ground-truth
# manifest, so both the v1 and the corrected arm are judged on the same
# basis and the two reports stay directly comparable.
SATISFIABLE_MANIFEST="data/manifest.parquet"
VALIDITY_CACHE="outputs/audit/validity_cache_v1.json"
RESUME_ON=""
DEADLINE=""
ONLY=""
ITERATIONS=30000

while [[ $# -gt 0 ]]; do
  case "$1" in
    --train-config) TRAIN_CONFIG="$2"; shift 2 ;;
    --dataset-dir) DATASET_DIR="$2"; shift 2 ;;
    --run-on) RUN_ON="$2"; shift 2 ;;
    --run-off) RUN_OFF="$2"; shift 2 ;;
    --arm-on) ARM_ON="$2"; shift 2 ;;
    --arm-off) ARM_OFF="$2"; shift 2 ;;
    --out-root) OUT_ROOT="$2"; shift 2 ;;
    --ema-root) EMA_ROOT="$2"; shift 2 ;;
    --accept-targets) ACCEPT_TARGETS="$2"; shift 2 ;;
    --synth-targets) SYNTH_TARGETS="$2"; shift 2 ;;
    --resume-on) RESUME_ON="$2"; shift 2 ;;
    --iterations) ITERATIONS="$2"; shift 2 ;;
    --deadline) DEADLINE="$2"; shift 2 ;;
    --only) ONLY="$2"; shift 2 ;;
    --list) echo "phases: preflight train_on train_off verify_on verify_off \
validation_targets ema_sample_on ema_sample_off ema_select_on ema_select_off \
acceptance_sample_on acceptance_sample_off acceptance_eval_on acceptance_eval_off \
family_density satisfiable summary"; exit 0 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done

mkdir -p "$LOGDIR" "$MARKDIR" "$OUT_ROOT" "$EMA_ROOT"

PY=(micromamba run -n metamaterials python)

log() { printf '[%s] %s\n' "$(date '+%F %T')" "$*" | tee -a "$LOGDIR/matched.log"; }

minutes_now() { local h m; h=$(date +%H); m=$(date +%M); echo $((10#$h * 60 + 10#$m)); }
deadline_minutes() {
  local h m now d
  h="${DEADLINE%%:*}"; m="${DEADLINE##*:}"
  now=$(minutes_now); d=$((10#$h * 60 + 10#$m))
  (( d < now )) && d=$((d + 1440))
  echo "$d"
}
past_deadline() {
  [[ -z "$DEADLINE" ]] && return 1
  (( $(minutes_now) >= $(deadline_minutes) ))
}

phase() {  # name, command...
  local name="$1"; shift
  local marker="$MARKDIR/$name.done"
  if [[ -f "$marker" ]]; then log "SKIP $name (already done)"; return 0; fi
  if [[ -n "$ONLY" && "$ONLY" != "$name" ]]; then log "SKIP $name (--only $ONLY)"; return 0; fi
  if past_deadline; then log "SKIP $name (past --deadline $DEADLINE)"; return 0; fi
  log "START $name"
  local start=$SECONDS
  if "$@" >"$LOGDIR/$name.log" 2>&1; then
    touch "$marker"
    log "DONE  $name ($(( (SECONDS - start) / 60 )) min)"
    return 0
  fi
  log "FAIL  $name (see $LOGDIR/$name.log)"
  return 1
}

train_with_deadline() {
  if [[ -z "$DEADLINE" ]]; then "$@"; return $?; fi
  local remaining=$(( $(deadline_minutes) - $(minutes_now) ))
  if (( remaining <= 0 )); then
    log "SKIP training (past --deadline $DEADLINE)"
    return 1
  fi
  log "training budget before --deadline $DEADLINE: $(( remaining / 60 )) min"
  timeout "${remaining}m" "$@"
}

train_arm() {  # run_dir, extra args...
  local run_dir="$1"; shift
  train_with_deadline "${PY[@]}" -m src.train \
    --train-config "$TRAIN_CONFIG" --run-dir "$run_dir" \
    --max-iterations "$ITERATIONS" "$@"
}

sample_dir() {  # ckpt, targets, out_dir, weights, n_per_target, seed
  local ckpt="$1" targets="$2" out="$3" weights="$4" n="$5" seed="$6"
  "${PY[@]}" -m src.sample --checkpoint "$ckpt" --targets "$targets" \
    --out-dir "$out" --n-per-target "$n" --seed "$seed" --weights "$weights"
}

eval_dir() {  # samples_dir, out_dir, config
  local samples="$1" out="$2" config="$3"; shift 3
  "${PY[@]}" -m src.evaluate --config "$config" --samples-dir "$samples" --out-dir "$out" "$@"
}

sample_weight_choices() {  # run_dir, out_prefix, targets, n_per_target, seed
  local run_dir="$1" prefix="$2" targets="$3" n="$4" seed="$5"
  local weight tag
  for weight in live ema-0.999 ema-0.9995 ema-0.9999; do
    case "$weight" in
      live) tag=live ;;
      ema-0.999) tag=ema0999 ;;
      ema-0.9995) tag=ema09995 ;;
      ema-0.9999) tag=ema09999 ;;
    esac
    if sample_dir "$run_dir/ckpt.pt" "$targets" "$prefix/$tag" "$weight" "$n" "$seed"; then
      echo "SAMPLED $weight -> $prefix/$tag"
    else
      echo "UNAVAILABLE $weight (checkpoint lacks the requested shadow); continuing"
    fi
  done
}

selected_weight() {  # arm -> weight name recorded by scripts/select_ema_weights.py
  "${PY[@]}" -c "
import json, pathlib, sys
path = pathlib.Path('$EMA_ROOT/$1_weights.json')
if not path.is_file():
    sys.exit('missing validation weight selection for $1')
print(json.loads(path.read_text())['selected_weight'])"
}

# ---------------------------------------------------------------- phase 0
preflight() {
  local f
  echo "--- GPU ---"
  nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || return 1
  echo "--- inputs ---"
  for f in "$DATASET_DIR/dataset_train.h5" "$DATASET_DIR/dataset_val.h5" \
           "$DATASET_DIR/manifest.parquet" "$ACCEPT_TARGETS" "$SYNTH_TARGETS" \
           "$TRAIN_CONFIG" configs/model_baseline.yaml configs/evaluate.yaml; do
    if [[ ! -f "$f" ]]; then echo "MISSING $f"; return 1; fi
    echo "ok $f"
  done
  echo "--- train config ---"
  "${PY[@]}" - <<PY || return 1
from src.config import load_yaml
cfg = load_yaml("$TRAIN_CONFIG")
train = cfg.get("train", cfg)
print("data.hdf5      ", cfg["data"]["hdf5"])
print("min_samples    ", cfg["data"]["min_samples"])
print("seed           ", cfg["seed"])
print("grad_clip      ", train["optimizer"]["grad_clip"])
print("lambda_1       ", train["physics_loss"]["lambda_1"])
assert abs(float(train["optimizer"]["grad_clip"]) - 1.0) < 1e-12, "grad_clip must be 1.0"
print("preflight-config-ok")
PY
  echo "--- manifest sanity ---"
  "${PY[@]}" - <<PY || return 1
import pandas as pd
m = pd.read_parquet("$DATASET_DIR/manifest.parquet")
print("rows", len(m), "splits", m["split"].value_counts().to_dict())
print("families", m["family"].value_counts().to_dict())
print("preflight-manifest-ok")
PY
  echo preflight-ok
}
phase preflight preflight

# ---------------------------------------------------------------- phase 1
if [[ -n "$RESUME_ON" ]]; then
  phase train_on train_arm "$RUN_ON" --resume-from "$RESUME_ON"
else
  phase train_on train_arm "$RUN_ON"
fi
phase train_off train_arm "$RUN_OFF" --physics-ablation

phase verify_on "${PY[@]}" baseline/scripts/verify_training_run.py \
  --run-dir "$RUN_ON" --expect-iterations "$ITERATIONS" --out "outputs/audit/verify_${ARM_ON}.json"
phase verify_off "${PY[@]}" baseline/scripts/verify_training_run.py \
  --run-dir "$RUN_OFF" --expect-iterations "$ITERATIONS" --out "outputs/audit/verify_${ARM_OFF}.json"

# ---------------------------------------------------------------- phase 2
phase validation_targets "${PY[@]}" scripts/build_validation_targets.py \
  --dataset "$DATASET_DIR/dataset_val.h5" --out "$EMA_ROOT/targets.csv"

phase ema_sample_on sample_weight_choices "$RUN_ON" "$EMA_ROOT/$ARM_ON" \
  "$EMA_ROOT/targets.csv" 5 0
phase ema_sample_off sample_weight_choices "$RUN_OFF" "$EMA_ROOT/$ARM_OFF" \
  "$EMA_ROOT/targets.csv" 5 0

select_weights() {  # arm
  "${PY[@]}" scripts/select_ema_weights.py --arm "$1" \
    --sample-dir "live=$EMA_ROOT/$1_live" \
    --sample-dir "ema-0.999=$EMA_ROOT/$1_ema0999" \
    --sample-dir "ema-0.9995=$EMA_ROOT/$1_ema09995" \
    --sample-dir "ema-0.9999=$EMA_ROOT/$1_ema09999" \
    --out "$EMA_ROOT/$1_weights.json"
}
phase ema_select_on select_weights "$ARM_ON"
phase ema_select_off select_weights "$ARM_OFF"

# ---------------------------------------------------------------- phase 3
sample_acceptance_arm() {  # arm, run_dir
  local arm="$1" run_dir="$2"
  local weight
  weight="$(selected_weight "$arm")" || return 1
  echo "arm=$arm validation-selected weight=$weight"
  sample_dir "$run_dir/ckpt.pt" "$ACCEPT_TARGETS" \
    "$OUT_ROOT/$arm" "$weight" 1 0 || return 1
  sample_dir "$run_dir/ckpt.pt" "$SYNTH_TARGETS" \
    "$OUT_ROOT/${arm}_synthetic" "$weight" 1 0 || return 1
}

eval_acceptance_arm() {  # arm
  local arm="$1"
  eval_dir "$OUT_ROOT/$arm" "$OUT_ROOT/evaluate_$arm" configs/evaluate.yaml || return 1
  eval_dir "$OUT_ROOT/${arm}_synthetic" "$OUT_ROOT/evaluate_${arm}_synthetic" \
    configs/evaluate.yaml || return 1
}

phase acceptance_sample_on sample_acceptance_arm "$ARM_ON" "$RUN_ON"
phase acceptance_sample_off sample_acceptance_arm "$ARM_OFF" "$RUN_OFF"

phase acceptance_eval_on eval_acceptance_arm "$ARM_ON"
phase acceptance_eval_off eval_acceptance_arm "$ARM_OFF"

phase family_density "${PY[@]}" scripts/compare_family_density_validity.py \
  --manifest "$DATASET_DIR/manifest.parquet" \
  --samples "50 held-out (physics-on)=$OUT_ROOT/$ARM_ON,$ACCEPT_TARGETS" \
  --samples "108 off-manifold (physics-on)=$OUT_ROOT/${ARM_ON}_synthetic,$SYNTH_TARGETS" \
  --samples "50 held-out (physics-off)=$OUT_ROOT/$ARM_OFF,$ACCEPT_TARGETS" \
  --samples "108 off-manifold (physics-off)=$OUT_ROOT/${ARM_OFF}_synthetic,$SYNTH_TARGETS" \
  --out "$OUT_ROOT/family_density_validity"

# ---------------------------------------------------------------- phase 3b
# The satisfiable-subset protocol: report validity both on the full target
# set and on the subset whose targets are physically reachable in the
# training density band, without ever substituting one for the other.
satisfiable() {
  local arm
  for arm in "$ARM_ON" "$ARM_OFF"; do
    "${PY[@]}" baseline/scripts/acceptance_satisfiable_subset.py \
      --targets "$ACCEPT_TARGETS" \
      --eval "$OUT_ROOT/evaluate_$arm" \
      --manifest "$SATISFIABLE_MANIFEST" \
      --validity-cache "$VALIDITY_CACHE" \
      --out "$OUT_ROOT/satisfiable_$arm" || return 1
  done
  "${PY[@]}" baseline/scripts/acceptance_satisfiable_subset.py \
    --targets "$SYNTH_TARGETS" \
    --eval "$OUT_ROOT/evaluate_${ARM_ON}_synthetic" \
    --manifest "$SATISFIABLE_MANIFEST" \
    --validity-cache "$VALIDITY_CACHE" \
    --out "$OUT_ROOT/satisfiable_${ARM_ON}_synthetic" || return 1
  "${PY[@]}" baseline/scripts/acceptance_satisfiable_subset.py \
    --targets "$SYNTH_TARGETS" \
    --eval "$OUT_ROOT/evaluate_${ARM_OFF}_synthetic" \
    --manifest "$SATISFIABLE_MANIFEST" \
    --validity-cache "$VALIDITY_CACHE" \
    --out "$OUT_ROOT/satisfiable_${ARM_OFF}_synthetic" || return 1
}
phase satisfiable satisfiable

# ---------------------------------------------------------------- summary
summary() {
  "${PY[@]}" scripts/summarize_final.py \
    --eval "physics-on (50 held-out)=$OUT_ROOT/evaluate_$ARM_ON" \
    --eval "physics-off (50 held-out)=$OUT_ROOT/evaluate_$ARM_OFF" \
    --eval "physics-on (108 off-manifold)=$OUT_ROOT/evaluate_${ARM_ON}_synthetic" \
    --eval "physics-off (108 off-manifold)=$OUT_ROOT/evaluate_${ARM_OFF}_synthetic" \
    --out "$OUT_ROOT/summary" || return 1
  echo "--- artifacts ---"
  ls -1 "$OUT_ROOT"/summary.* "$OUT_ROOT"/family_density_validity.* \
         "$OUT_ROOT"/satisfiable_*.json \
         outputs/audit/verify_*.json 2>/dev/null || true
}
phase summary summary

log "MATCHED-ARM PIPELINE FINISHED"
