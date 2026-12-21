#!/bin/bash
# Runs the full pbc_cumulus chain for one horizon (both terciles, f1 and f2) on one machine,
# then scores the models with batch_metrics. The Azure counterpart of run_pbc_aifs.sh: stages
# run in order, which replaces Slurm's afterok dependencies.
#
# Usage (from the repo root, with data/, models/ and eval/ linked to the PBC folders):
#   src/pipeline/run_pbc_cumulus.sh <horizon> [target_dates]
#   src/pipeline/run_pbc_cumulus.sh 15                    # 2021-2024 (std_cumulus_test)
#   src/pipeline/run_pbc_cumulus.sh 22 202101             # one month, for testing
# On Azure it runs through azureml/pbc_cumulus_chain.yaml.
#
# Stages (set a flag to false to skip a stage, e.g. when rerunning after a failure):
#   cumulus      raw Cumulus probabilities in the model layout (baseline)
#   cumuluspp    Debias++ on std_tune for the 3 margins, then their wtd_mse (the tuner reads these)
#   tuner        per target, the cumuluspp setting with the lowest wtd_mse over the 3 years before
#   perpp        Persistence++ (one tercile at a time: each run peaks at about 120 GB)
#   projectors   make each f1/f2 pair valid probabilities (needs f1 and f2)
#   pbc          pbc_cumulus, the equal-weight average of the two projected tracks
#   metrics      wtd_mse and lat_lon_mse for cumulus, the two projected tracks and pbc_cumulus
run_cumulus=true
run_cumuluspp=true
run_tuner=true
run_perpp=true
run_projectors=true
run_pbc=true
run_metrics=true

horizon=${1:?"usage: $0 <horizon: 15 or 22> [target_dates, default std_cumulus_test]"}
target_dates=${2:-std_cumulus_test}
f_vals=(f1 f2)

cd "$( dirname "$0" )/../.."
export PYTHONPATH=src
failed=()

stage() { echo; echo "== $(date -u '+%Y-%m-%d %H:%M:%S') | $*"; }
# Runs a command and records it if it fails, so later stages still run and the summary lists it
run() { echo "+ $*"; "$@" || { echo "FAILED: $*"; failed+=("$*"); }; }
# Counts forecast files for a model and task
count() { find "models/$1/submodel_forecasts/$2/$3" -name "*.nc" 2>/dev/null | wc -l; }

echo "pbc_cumulus chain: horizon $horizon, target dates $target_dates"

if [ "$run_cumulus" = true ]; then
    stage "raw cumulus"
    for f in "${f_vals[@]}"; do
        run python src/models/cumulus/batch_predict.py imerg-${f}_pr $horizon -t $target_dates
    done
fi

if [ "$run_cumuluspp" = true ]; then
    # cumuluspp is light (about 14 GB), so f1 and f2 run side by side
    stage "cumuluspp on std_tune, then its wtd_mse (f1 and f2 in parallel)"
    pids=()
    for f in "${f_vals[@]}"; do
        ( python src/models/cumuluspp/bulk_batch_predict.py imerg-${f}_pr $horizon -t std_tune \
          && python src/models/cumuluspp/bulk_batch_predict.py imerg-${f}_pr $horizon -t std_tune -mo -se ) &
        pids+=($!)
    done
    for pid in "${pids[@]}"; do wait $pid || failed+=("cumuluspp (pid $pid)"); done
    # bulk_batch_predict hides each run's output, so check that the 3 score files exist
    for f in "${f_vals[@]}"; do
        n=$(find eval/metrics/cumuluspp -maxdepth 4 -name "wtd_mse-imerg-${f}_pr_${horizon}-std_tune.zarr" 2>/dev/null | wc -l)
        echo "cumuluspp wtd_mse files for $f: $n (expected 3)"
        [ "$n" -eq 3 ] || failed+=("cumuluspp metrics for $f: $n of 3")
    done
fi

if [ "$run_tuner" = true ]; then
    stage "tuner"
    for f in "${f_vals[@]}"; do
        run python src/models/tuner/batch_predict.py imerg-${f}_pr $horizon -mn cumuluspp -y 3 -t $target_dates
    done
fi

if [ "$run_perpp" = true ]; then
    stage "perpp_cumulus (f1, then f2)"
    for f in "${f_vals[@]}"; do
        run python src/models/perpp_cumulus/batch_predict.py imerg-${f}_pr $horizon -t $target_dates
    done
fi

if [ "$run_projectors" = true ]; then
    stage "projectors"
    run python src/models/projector/batch_predict.py imerg-pr $horizon -mn tuned_cumuluspp -sn tuned_cumuluspp_on_years3_marginNone -q 2 -t $target_dates
    run python src/models/projector/batch_predict.py imerg-pr $horizon -mn perpp_cumulus -sn perpp_cumulus-yearsall_marginNone_clim20 -q 2 -t $target_dates
fi

if [ "$run_pbc" = true ]; then
    stage "pbc_cumulus"
    for f in "${f_vals[@]}"; do
        run python src/models/pbc_cumulus/bulk_batch_predict.py imerg-${f}_pr $horizon -t $target_dates
    done
fi

# Model and submodel names, used for the metrics and the summary
models=(cumulus proj_tuned_cumuluspp proj_perpp_cumulus pbc_cumulus)
declare -A submodel=(
    [cumulus]=cumulus
    [proj_tuned_cumuluspp]=proj_tuned_cumuluspp_on_years3_marginNone
    [proj_perpp_cumulus]=proj_perpp_cumulus-yearsall_marginNone_clim20
    [pbc_cumulus]=pbc_cumulus-yearsall_marginNone_equal
)

if [ "$run_metrics" = true ]; then
    # Each batch_metrics run needs about 15 GB, so the 4 models of one tercile run side by side
    stage "metrics (wtd_mse, lat_lon_mse)"
    for f in "${f_vals[@]}"; do
        pids=()
        for model in "${models[@]}"; do
            python src/models/batch_metrics.py imerg-${f}_pr $horizon -mn $model -sn ${submodel[$model]} \
                -t $target_dates -m wtd_mse lat_lon_mse &
            pids+=($!)
        done
        for pid in "${pids[@]}"; do wait $pid || failed+=("metrics $f (pid $pid)"); done
    done
fi

stage "summary: forecast files per model"
for model in "${models[@]}" tuned_cumuluspp perpp_cumulus; do
    case $model in
        tuned_cumuluspp) sn=tuned_cumuluspp_on_years3_marginNone ;;
        perpp_cumulus) sn=perpp_cumulus-yearsall_marginNone_clim20 ;;
        *) sn=${submodel[$model]} ;;
    esac
    echo "$model: f1 $(count $model $sn imerg-f1_pr_$horizon), f2 $(count $model $sn imerg-f2_pr_$horizon)"
done

if [ ${#failed[@]} -gt 0 ]; then
    echo; echo "FAILED steps (${#failed[@]}):"; printf '  %s\n' "${failed[@]}"
    exit 1
fi
echo; echo "All stages finished for horizon $horizon"
