#!/bin/bash
# Run the classical and the learned (ML) pipelines on the same products,
# REPS times, and score them, so compare_pipelines.py can put the results
# side by side (scores, and timings as mean ± standard deviation over the
# repetitions).
#
#     reports/scripts/compare_pipelines.sh [dev|val|both]     (default: both)
#
# Per split and repetition, with the current labels and code:
#   back alone   (src/evaluation/back.py, hand-labeled photos): classical, ml
#   front alone  (src/evaluation/front.py, no cache): locate (classical), yolo (ML)
#   whole app    (src/evaluation/end_to_end.py): back {classical, ml} x
#                front {locate, yolo}; the app pairs classical+locate and
#                ml+yolo, the crossed pairs isolate each half.
# "ml" is the learned back with its defaults (extra detector passes on);
# ML_SET="NAME=VALUE" changes one of its settings, e.g. ML_SET="FALLBACK_PASSES=()".
# On dev the learned models are the cross-validation folds that didn't train
# on each product (out-of-fold); on val, the installed models/*.onnx.
#
# Every run is tagged cmp_<RUN>_r<rep>_<split>_<name> (RUN defaults to
# today's date, UTC) and skipped if the run folder already holds a finished
# run of that tag, so after a crash rerunning the same command finishes the
# missing ones. Repetitions run in order (all of r1 is queued before r2), so
# a partial run already has whole repetitions to look at.
# Everything of a RUN goes to one folder, data/evaluation/cmp_<RUN>/:
#     comparison.md, comparison_<split>.png   tables and charts (written at the end)
#     runs/<evaluation folder>/                each run's CSV + report, moved here
#                                              from data/evaluation/ when it finishes
#     logs/<tag>.log, logs/comparison.log
# To redo only the tables and charts (also on a partial run):
#     python reports/scripts/compare_pipelines.py --run <RUN>
#
# Environment: RUN, REPS (repetitions, default 5), WORKERS (per run,
# default 12), PARALLEL (runs at once, default 4), CPUS (cores all runs are
# pinned to, default 0-47), LIMIT (products per run, smoke test), ML_SET,
# BACK_CV, BACK_CLS_CV, FRONT_CV (dev fold tags).
set -u
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
cd "$ROOT"
RUN=${RUN:-$(date -u +%Y%m%d)}
REPS=${REPS:-5}
WORKERS=${WORKERS:-12}
PARALLEL=${PARALLEL:-4}
CPUS=${CPUS:-0-47}
ML_SET=${ML_SET:-}
BACK_CV=${BACK_CV:-yolo26n_1280_v4}
BACK_CLS_CV=${BACK_CLS_CV:-yolo26n_cls_640_v2}
FRONT_CV=${FRONT_CV:-yolo26n_1024}
LIMIT_ARGS=(${LIMIT:+--limit "$LIMIT"})
SPLITS=${1:-both}
[ "$SPLITS" = both ] && SPLITS="dev val"
OUT=data/evaluation/cmp_${RUN}
LOGS=$OUT/logs
mkdir -p "$LOGS" "$OUT/runs"
command -v pixi > /dev/null || export PATH=$PATH:$HOME/privado/.pixi/bin:$HOME/.pixi/bin
# One OCR/ONNX/BLAS thread per worker process, and every process pinned to
# CPUS: without that OpenCV and BLAS start one thread per core in each worker
# (224 cores here), the load went past 700 and the container was restarted
# three times. nice: the server is shared.
RUNNER="nice -n 10 taskset -c $CPUS env ORT_THREADS=1 OMP_THREAD_LIMIT=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 pixi run"

done_run() { ls "$OUT"/runs/*_"$1"/*.csv > /dev/null 2>&1; }
# The evaluations write to data/evaluation/<kind>_<split>_<time>_<tag>/ and point
# data/evaluation/latest/ at it; move it into the run folder and repoint those links.
collect() {
  local d n l t
  for d in data/evaluation/*_"$1"; do
    [ -d "$d" ] || continue
    n=$(basename "$d")
    mv "$d" "$OUT/runs/"
    for l in data/evaluation/latest/*; do
      t=$(readlink "$l") || continue
      case "$t" in "../$n/"*) ln -sfn "../cmp_${RUN}/runs/${t#../}" "$l" ;; esac
    done
  done
}
job() {  # name, pixi task, args...
  local name=cmp_${RUN}_$1 task=$2; shift 2
  if done_run "$name"; then echo "skip $name (done)"; return; fi
  while (( $(jobs -rp | wc -l) >= PARALLEL )); do wait -n; done
  echo "[$(date -u +%T)] start $name"
  ( $RUNNER "$task" --workers "$WORKERS" --tag "$name" "${LIMIT_ARGS[@]}" "$@" > "$LOGS/$name.log" 2>&1 \
      && collect "$name" && echo "[$(date -u +%T)] done $name" \
      || echo "[$(date -u +%T)] FAILED $name (see $LOGS/$name.log)" ) &
}

echo "[$(date -u +%T)] RUN=$RUN REPS=$REPS splits: $SPLITS; ml: ${ML_SET:-defaults}"
back_set=(${ML_SET:+--set "ml.$ML_SET"}) e2e_set=(${ML_SET:+--set "$ML_SET"})
for rep in $(seq 1 "$REPS"); do
  for split in $SPLITS; do
    r=r${rep}_${split}
    back_ml=() e2e_ml=() front_cv=()
    if [ "$split" = dev ]; then
      back_ml=(--cv-tag "$BACK_CV" --cls-cv-tag "$BACK_CLS_CV")
      e2e_ml=(--back-cv-tag "$BACK_CV" --back-cls-cv-tag "$BACK_CLS_CV")
      front_cv=(--front-cv-tag "$FRONT_CV")
    fi
    job "${r}_back_classical" eval --split "$split" --hand-only --back classical
    job "${r}_back_ml" eval --split "$split" --hand-only --back ml "${back_ml[@]}" "${back_set[@]}"
    job "${r}_front_locate" eval-front --split "$split" --method locate --no-cache
    job "${r}_front_yolo" eval-front --split "$split" --method yolo --cv-tag "$FRONT_CV" --no-cache
    for front in locate yolo; do
      job "${r}_e2e_classical_$front" eval-e2e --split "$split" \
        --back-method classical --front-method "$front" "${front_cv[@]}"
      job "${r}_e2e_ml_$front" eval-e2e --split "$split" \
        --back-method ml --front-method "$front" "${e2e_ml[@]}" "${front_cv[@]}" "${e2e_set[@]}"
    done
  done
done
wait
echo "[$(date -u +%T)] all runs finished; writing the tables and charts"
nice -n 10 pixi run python reports/scripts/compare_pipelines.py --run "$RUN" > "$LOGS/comparison.log" 2>&1 \
  && echo "[$(date -u +%T)] report: $OUT/comparison.md (+ comparison_<split>.png)" \
  || echo "[$(date -u +%T)] report FAILED (see $LOGS/comparison.log)"
