#!/usr/bin/env bash
# Rerun every experiment behind a number of the report and compare each result file with
# its copy in published_results/ (all fields but "git" and "seconds"; numbers that differ
# only in their last digits are accepted, see scripts/compare_results.py).
#
# Without data (--without-data): copy published_results/ into results/, redraw the
# figures, Table 2 and report/numbers.md from it, and check that Table 2 and
# report/numbers.md are the versioned ones, byte for byte. The figures are redrawn from the
# same numbers; their PDF bytes match the versioned ones on macOS, not on every system
# (the text layout can move by a few points), so a difference there is only reported.
# No experiment runs, no data is read.
#
# With data, before: a clone with the full git history, the environment installed and the
# data downloaded (scripts/download_data.py all). The script builds the compact Indigo pack
# with the pcor of the test fakes and the image manifests itself. See "Reproduce" in
# README.md.
#
# The test stage of each script runs once: it refuses to start if its _test.json already
# exists in results/. Start from an empty results/ folder (the full run stops at once if
# results/ holds a test-stage result, for example after --without-data).
#
# Usage:
#     bash scripts/reproduce.sh              # about 1 h 10 min on an Apple M2 laptop, without the CNN
#                                            # (Table 2 then takes the CNN rows from the
#                                            # published CNN result)
#     bash scripts/reproduce.sh --with-cnn   # adds the CNN oracle, scored with the published
#                                            # networks (published_results/cnn_models/,
#                                            # about 50 min more)
#     bash scripts/reproduce.sh --with-cnn-training   # adds the CNN oracle, trained again
#                                                     # (about 10 h more)
#     bash scripts/reproduce.sh --without-data   # figures and tables only, a few seconds
# Stops at the first error. Then redraws the figures, Table 2 and report/numbers.md.

set -euo pipefail
cd "$(dirname "$0")/.."

WITH_CNN=0
CNN_ARGS=(--networks published_results/cnn_models)
WITHOUT_DATA=0
for arg in "$@"; do
    case "$arg" in
        --with-cnn) WITH_CNN=1 ;;
        --with-cnn-training) WITH_CNN=1; CNN_ARGS=() ;;
        --without-data) WITHOUT_DATA=1 ;;
        *) echo "unknown option: $arg" >&2; exit 2 ;;
    esac
done

PY=${PYTHON:-python}

# result file of a config, as the scripts name it: <config>_<sha1 of its text, 8>[_test].json
result_of() {
    local hash
    hash=$($PY -c "import hashlib,sys; print(hashlib.sha1(open(sys.argv[1], 'rb').read()).hexdigest()[:8])" "configs/$1.yaml")
    echo "$1_${hash}$2.json"
}

draw() {  # draw <folder of result files read by report_numbers>
    echo "== figures, Table 2, report/numbers.md"
    # a fixed creation date makes the PDF files the same byte for byte from run to run
    export SOURCE_DATE_EPOCH=0
    $PY -m experiments.fig1
    $PY -m experiments.noise_sources --figure "results/$(result_of noise_sources "")"
    $PY -m experiments.flip_models --figure "results/$(result_of flip_models "")"
    $PY -m experiments.fig2
    $PY -m experiments.fig3
    $PY -m experiments.table2
    $PY -m experiments.report_numbers --results "$1"
}

if [ "$WITHOUT_DATA" = 1 ]; then
    if [ "$WITH_CNN" = 1 ]; then
        echo "--with-cnn(-training) and --without-data do not go together" >&2; exit 2
    fi
    mkdir -p results
    for f in published_results/*.json; do
        target="results/$(basename "$f")"
        if [ -e "$target" ] && ! cmp -s "$f" "$target"; then
            echo "$target exists and differs from $f: move it away first" >&2; exit 1
        fi
        cp "$f" "$target"
    done
    draw published_results
    if git rev-parse --git-dir > /dev/null 2>&1; then
        if ! git diff --quiet -- report/table2.tex report/numbers.md; then
            echo "report/table2.tex or report/numbers.md differ from the versioned ones:" >&2
            git diff --stat -- report/table2.tex report/numbers.md >&2
            exit 1
        fi
        echo "report/table2.tex and report/numbers.md are the versioned ones, byte for byte"
        if git diff --quiet -- report/figures; then
            echo "the figures are the versioned ones, byte for byte"
        else
            echo "the figures were redrawn from the same numbers; their PDF bytes differ from the"
            echo "versioned ones, as expected on another system (text layout). To put the"
            echo "versioned files back: git checkout -- report/figures"
        fi
    fi
    exit 0
fi

run() {  # run <config> [--stage test]
    local name=$1; shift
    echo "== $name $*"
    $PY -m "experiments.$name" --config "configs/$name.yaml" "$@"
}

# The test stage runs once: stop now rather than after an hour of experiments.
if ls results/*_test.json > /dev/null 2>&1; then
    echo "results/ already holds test-stage results (for example after --without-data)." >&2
    echo "Move results/ away and start again: mv results results.old" >&2
    exit 1
fi

# 0. Compact Indigo pack, with the pcor of the test fakes, and image manifests.
echo "== compact Indigo pack and manifests"
$PY scripts/make_compact.py --test-pcor  # files already built are kept
# a file of fakes built earlier without --test-pcor would keep pcor at NaN: refuse it
$PY - <<'PYEOF'
import glob
import sys

import numpy as np

bad = [p for p in sorted(glob.glob("dataset/indigo_compact/*fake*.npz"))
       if np.isnan(np.load(p)["pcor"]).any()]
if bad:
    sys.exit(f"{len(bad)} files of fakes have no pcor for the test templates; rebuild them: "
             'python scripts/make_compact.py --test-pcor --overwrite --only "*fake*"')
PYEOF
$PY scripts/make_manifest.py

# 1. Originals only (no stage cut); session_change also reads the fakes of the development
#    templates, to train its oracle reference.
ORIGINALS=(noise_sources noise_sources_no_frame flip_models threshold_transfer session_change)
for name in "${ORIGINALS[@]}"; do
    run "$name"
done

# 2. Test stage: the frozen methods, run once on the test fakes.
TEST=(fake_free_detection two_pass_prediction supervised_oracle averaging_likelihood_ratio
      best_of_three context_mask threshold_transfer_fakes)
if [ "$WITH_CNN" = 1 ]; then
    TEST+=(cnn_oracle)  # needs the supervised_oracle test result, written just before
fi
for name in "${TEST[@]}"; do
    if [ "$name" = cnn_oracle ]; then
        run "$name" --stage test ${CNN_ARGS[@]+"${CNN_ARGS[@]}"}
    else
        run "$name" --stage test
    fi
done

# 3. The announced paired tests read the test results above.
run announced_tests

# 4. Compare with the published copies.
echo "== comparison with published_results/"
failed=0
check() {  # check <file> [ignored paths]
    local file=$1; shift
    $PY scripts/compare_results.py "results/$file" "published_results/$file" --ignore "$@" \
        || failed=1
}
for name in "${ORIGINALS[@]}"; do
    check "$(result_of "$name" "")"
done
for name in "${TEST[@]}"; do
    if [ "$name" = cnn_oracle ]; then
        # the path of the logistic result it checks against, and the software versions
        check "$(result_of "$name" _test)" "config.*_reference" consistency.reference software
    else
        check "$(result_of "$name" _test)"
    fi
done
# the names of the files it read
check "$(result_of announced_tests "")" "sources.*.file"

# 5. Without --with-cnn, the CNN rows of Table 2 come from the published CNN result.
if [ "$WITH_CNN" = 0 ]; then
    cnn="$(result_of cnn_oracle _test)"
    if [ ! -e "results/$cnn" ]; then
        echo "== CNN not rerun: published_results/$cnn copied into results/ for Table 2"
        cp "published_results/$cnn" "results/$cnn"
    fi
fi

# 6. Figures, Table 2 and the numbers of the report, from the new result files.
draw results

if [ "$failed" = 1 ]; then
    echo "some result files differ from their published copy beyond rounding (see above)"
    exit 1
fi
echo "every result file matches its published copy"
