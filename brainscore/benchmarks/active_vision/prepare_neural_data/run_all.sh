#!/bin/bash
# Macaque recordings (Zhang et al. 2025) -> the dataset the benchmark reads. See README.md here.
#   bash brainscore/benchmarks/active_vision/prepare_neural_data/run_all.sh <osf folder> <neuron folder> <output folder>
# The parameters are the ones used for the paper.
set -euo pipefail
OSF="${1:?OSF folder (imageset/, RM006/, RM008/)}"; NEURONS="${2:?folder with RM006/ and RM008/ neuron .mat files}"; OUT="${3:?output folder}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; PY="${PYTHON:-python}"
"$PY" "$HERE/step1_select_trials.py" --raw-root "$OSF" --neurons-root "$NEURONS" --output-root "$OUT/selection" \
    --sessions-per-monkey 7 8 --minimum-trials 500 --maximum-trials 1000 --minimum-fixations 2 \
    --minimum-fixation-seconds .080 --seed 0
"$PY" "$HERE/step2_build_dataset.py" --selection-root "$OUT/selection" --raw-root "$OSF" --neurons-root "$NEURONS" \
    --output-root "$OUT/dataset"
"$PY" "$HERE/step3_check_dataset.py" --output-root "$OUT/dataset"
echo "Now move or link $OUT/dataset to \$BRAINSCORE_DATA_HOME/active_vision/macaque"
