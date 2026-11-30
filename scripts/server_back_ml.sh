#!/usr/bin/env bash
# Runs the learned back pipeline's server steps (ML_PIPELINE_PLAN.md §10)
# and packs what is needed back on the local machine into
# back_ml_results_<RUN>.tar.gz at the project root.
#
#     scripts/server_back_ml.sh
#
# Steps: classical val baseline, automatic boxes, back detector (5 folds +
# final), dev out-of-fold evaluations (ml, hybrid with each value rule,
# end to end). The photo-type classifier is not trained here: its models
# are versioned in models/back_cls/ and copied to data/.
#
# Resuming: every run has a RUN id (default: the start time). Run again
# with the same id, `RUN=<id> scripts/server_back_ml.sh`, and the steps
# already done are skipped (detector folds already trained too). The tar
# is written at the end, also when a step fails.
#
# Settings (environment): RUN, WORKERS (evaluations and boxes, default 32),
# TRAIN_WORKERS (dataloader, default 16), CACHE (detector images: ram, disk
# or none; default ram, ~9 GB), DEVICE (default 0), TAG (detector, default
# yolo26n_1280), CLS_TAG (classifier, default yolo26n_cls_640).

set -euo pipefail
cd "$(dirname "$0")/.."

RUN=${RUN:-$(date +%Y%m%d_%H%M%S)}
WORKERS=${WORKERS:-32}
TRAIN_WORKERS=${TRAIN_WORKERS:-16}
CACHE=${CACHE:-ram}
DEVICE=${DEVICE:-0}
TAG=${TAG:-yolo26n_1280}
CLS_TAG=${CLS_TAG:-yolo26n_cls_640}
RULES=(unknown confident classical ml)

LOG_DIR=data/server_runs/$RUN
TARBALL=back_ml_results_$RUN.tar.gz
mkdir -p "$LOG_DIR"

say() { echo "[$(date +%T)] $*" | tee -a "$LOG_DIR/steps.log"; }

# step <name> <command...>: runs once per RUN, output to $LOG_DIR/<name>.log.
step() {
    local name=$1
    shift
    if [[ -f $LOG_DIR/$name.done ]]; then
        say "skip $name (done)"
        return
    fi
    say "start $name: $*"
    "$@" 2>&1 | tee "$LOG_DIR/$name.log"
    touch "$LOG_DIR/$name.done"
    say "end $name"
}

pack() {
    local status=$?
    say "packing $TARBALL (exit status $status)"
    local paths=("$LOG_DIR")
    local optional=(
        labels/back_boxes_auto/auto_boxes.jsonl
        "data/detector/back/$TAG"
        data/cache/back_ml
    )
    for path in "${optional[@]}"; do
        [[ -e $path ]] && paths+=("$path")
    done
    # Training curves and arguments, without the .pt weights.
    if [[ -d data/detector/back/runs/$TAG ]]; then
        while IFS= read -r file; do paths+=("$file"); done < <(
            find "data/detector/back/runs/$TAG" -name results.csv -o -name args.yaml
        )
    fi
    # The evaluation runs of this RUN (their folder names end in its tags).
    while IFS= read -r dir; do paths+=("$dir"); done < <(
        find data/evaluation -maxdepth 1 -type d -name "*_${RUN}_*"
    )
    tar -czf "$TARBALL" "${paths[@]}"
    say "wrote $TARBALL ($(du -h "$TARBALL" | cut -f1))"
}
trap pack EXIT

say "run $RUN on $(uname -n), commit $(git rev-parse --short HEAD)"
{
    git status --short
    nvidia-smi --query-gpu=name,memory.total --format=csv 2>/dev/null || true
} >"$LOG_DIR/environment.txt"

pixi install
pixi install -e detector

# The classifier's cross-validation models, versioned in models/.
mkdir -p data/detector/back_cls
cp -r "models/back_cls/$CLS_TAG" data/detector/back_cls/

# 0. Classical baseline on val, once.
step val_classical pixi run eval --split val --hand-only --workers "$WORKERS" \
    --tag "${RUN}_val_classical"

# 2. Automatic boxes.
step back_boxes pixi run back-boxes --workers "$WORKERS"

# 3. Detector: the folds without a held-out score yet.
folds=()
for fold in 0 1 2 3 4 all; do
    name=$fold
    [[ $fold != all ]] && name=fold$fold
    [[ -f data/detector/back/$TAG/$name.json ]] || folds+=("$fold")
done
if ((${#folds[@]})); then
    say "start train_detector: folds ${folds[*]}"
    pixi run -e detector train-back-detector --folds "${folds[@]}" \
        --workers "$TRAIN_WORKERS" --cache "$CACHE" --device "$DEVICE" --tag "$TAG" \
        2>&1 | tee -a "$LOG_DIR/train_detector.log"
    say "end train_detector"
else
    say "skip train_detector (all folds done)"
fi

# 5. Dev, out of fold.
step dev_ml pixi run eval --split dev --hand-only --workers "$WORKERS" --ocr-cache \
    --back ml --cv-tag "$TAG" --cls-cv-tag "$CLS_TAG" --tag "${RUN}_dev_ml"
for rule in "${RULES[@]}"; do
    step "dev_hybrid_$rule" pixi run eval --split dev --hand-only --workers "$WORKERS" \
        --ocr-cache --back hybrid --cv-tag "$TAG" --cls-cv-tag "$CLS_TAG" \
        --value-rule "$rule" --tag "${RUN}_dev_hybrid_$rule"
done
step e2e_dev_hybrid pixi run eval-e2e --split dev --workers "$WORKERS" \
    --back-method hybrid --back-cv-tag "$TAG" --back-cls-cv-tag "$CLS_TAG" \
    --tag "${RUN}_hybrid"

say "all steps done"
