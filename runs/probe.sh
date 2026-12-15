#!/bin/bash
#SBATCH --export=ALL,SARUS_HOME=TRUE
#SBATCH --job-name=probe
#SBATCH --partition=gpu
#SBATCH --account=cai_cv
#SBATCH --gres=gpu:1
#SBATCH --exclude=irvine,salinas
#SBATCH --time=24:00:00
#SBATCH --output=/cluster/home/%u/.logs/slurm/%j/%x_%j.out
#SBATCH --error=/cluster/home/%u/.logs/slurm/%j/%x_%j.err
#
# Probes the newest checkpoint of a trained d2g, d2g-pointer, d2tok-graph or d2tok-twin run for every
# task of `probe.Task`, and appends each task's test accuracy to `probe-<model>-<corpus>-<size>.csv`.
# MODEL=d2g-pointer-prediction reads a d2g-pointer run at the query rows of its decoders instead of
# the rows they write.
#
#   MODEL=d2tok-graph CORPUS=synthetic-floorplans-furnished SIZE=s-deep ORDER=walls-first RELATIONSHIP_ORDER=by-kind \
#   RUN_DIR=$HOME/.detr-cache/output/furnished-d2tok-graph-walls-first-by-kind-f32-seed0 \
#   READING=nodes INPUT=transcribed PLANS=1000 \
#   CACHE_DIR=$HOME/.detr-cache/corpora OUTPUT_DIR=$HOME/.detr-cache/output/probes \
#     sbatch runs/probe.sh
#
# RUN_DIR is the OUTPUT_DIR the run was trained into; its checkpoints are read from there.
# READING is which of the model's states the probe reads: encoder, nodes, nodes+relationships,
# encoder+nodes or encoder+nodes+relationships, the nodes and the relationships being the states of
# the decoder that writes each. INPUT is transcribed, the plan the model writes from the drawing,
# or teacher-forced, the plan as drawn.
# PLANS is how many plans of the training split the probe learns from, DEPTH how many times its
# query attends to the states, SEED which probe a setting trains, so that it can be repeated.

set -euo pipefail

: "${MODEL:?set MODEL to d2g, d2g-pointer, d2g-pointer-prediction, d2tok-graph or d2tok-twin}"
: "${RUN_DIR:?set RUN_DIR to the OUTPUT_DIR of the run to probe}"
: "${CACHE_DIR:?set CACHE_DIR to a directory that outlives the job, where the corpora are cached}"
: "${OUTPUT_DIR:?set OUTPUT_DIR to a directory that outlives the job, where the accuracies are written}"
export CORPUS="${CORPUS:-synthetic-floorplans-furnished}"
export SIZE="${SIZE:-s-deep}"
export ORDER="${ORDER:-walls-first}"
export RELATIONSHIP_ORDER="${RELATIONSHIP_ORDER:-by-kind}"
export READING="${READING:-nodes}"
export INPUT="${INPUT:-transcribed}"
export PLANS="${PLANS:-1000}"
export DEPTH="${DEPTH:-1}"
export SEED="${SEED:-0}"
export BRANCH="${BRANCH:-main}"
CHECKPOINT_DIR="$RUN_DIR/checkpoints"

mkdir -p "$CACHE_DIR" "$OUTPUT_DIR"
echo "probing $MODEL from $CHECKPOINT_DIR: $READING states, $INPUT plans, $PLANS training plans, depth $DEPTH, seed $SEED, from branch $BRANCH; accuracies in $OUTPUT_DIR"

printf '%s\tprobe-%s\t%s\t%s\t%s-%s-%s\t%s\t%s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$MODEL" "$CORPUS" "$SIZE" "$READING" "$INPUT" "$PLANS" "$OUTPUT_DIR" "${SLURM_JOB_ID:-none}" \
  >>"${SLURM_SUBMIT_DIR:-$PWD}/jobs.txt"

module load sarus/1.6.4

IMAGE="benikm91/dimwit-gpu:kv-cache-control-flow"
sarus pull "$IMAGE"

sarus run \
  --mount=type=bind,source="$CACHE_DIR",destination=/cache \
  --mount=type=bind,source="$OUTPUT_DIR",destination=/output \
  --mount=type=bind,source="$CHECKPOINT_DIR",destination=/checkpoints \
  "$IMAGE" \
  bash -c '
    set -euo pipefail
    export TMPDIR=/tmp
    export HF_HUB_CACHE=/cache/huggingface-cache
    export CHECKPOINT_DIR=/checkpoints
    export OUTPUT_DIR=/output

    cd /usr/src
    git clone --branch "$0" https://github.com/benikm91/detr-in-dimwit
    cd detr-in-dimwit
    unset DIMWIT_SKIP_SYNC DIMWIT_PYTHON_PATH DIMWIT_PYTHON_LIBRARY

    sbt "probe/runMain probeTasks $1 $2 $3 $4 $5 $6 $7 $8 $9 ${10}"
  ' "$BRANCH" "$MODEL" "$CORPUS" "$SIZE" "$ORDER" "$RELATIONSHIP_ORDER" "$READING" "$INPUT" "$PLANS" "$DEPTH" "$SEED"
