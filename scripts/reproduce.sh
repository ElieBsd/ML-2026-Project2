#!/usr/bin/env bash
# Rerun every experiment behind a number of the report and compare each result file with
# its copy in published_results/ (all fields but "git" and "seconds").
#
# Before: a clone with the full git history, the environment installed, the data
# downloaded (scripts/download_data.py all), the compact pack built with the pcor of the
# test fakes (scripts/make_compact.py --test-pcor) and the manifests written
# (scripts/make_manifest.py). See "Reproduce" in README.md.
#
# The test stage of each script runs once: it refuses to start if its _test.json already
# exists in results/. Start from an empty results/ folder.
#
# Usage:
#     bash scripts/reproduce.sh              # about 1 h, without the CNN
#     bash scripts/reproduce.sh --with-cnn   # adds the CNN oracle (test stage, about 3 h more)
# Stops at the first error. Then redraws the figures, Table 1 and report/numbers.md.

set -euo pipefail
cd "$(dirname "$0")/.."

WITH_CNN=0
for arg in "$@"; do
    case "$arg" in
        --with-cnn) WITH_CNN=1 ;;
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

run() {  # run <config> [--stage test]
    local name=$1; shift
    echo "== $name $*"
    $PY -m "experiments.$name" --config "configs/$name.yaml" "$@"
}

# 1. Originals only (no stage cut).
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
    run "$name" --stage test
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
# the names and commits of the files it read
check "$(result_of announced_tests "")" "sources.*.file" "sources.*.git"

# 5. Figures, Table 1 and the numbers of the report, from the new result files.
$PY -m experiments.fig1
$PY -m experiments.noise_sources --figure "results/$(result_of noise_sources "")"
$PY -m experiments.flip_models --figure "results/$(result_of flip_models "")"
$PY -m experiments.fig2
$PY -m experiments.fig3
$PY -m experiments.table1
$PY -m experiments.report_numbers

if [ "$failed" = 1 ]; then
    echo "some result files differ from their published copy (see above)"
    exit 1
fi
echo "every result file matches its published copy"
