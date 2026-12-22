#!/bin/bash
# Evaluates pbc_cumulus, its two projected tracks and raw Cumulus against climatology for one
# horizon, then compares them by RPSS on the dates they all share. The Azure counterpart of
# eval_msn.sh: climatology runs first, as the other models' RPSS depends on it.
#
# Usage (from the repo root, with data/, models/ and eval/ linked to the PBC folders, after
# run_pbc_cumulus.sh has finished for this horizon):
#   src/pipeline/eval_pbc_cumulus.sh <horizon> [target_dates]
#   src/pipeline/eval_pbc_cumulus.sh 15                   # 2021-2024 (std_cumulus_test)
# On Azure it runs through azureml/eval_pbc_cumulus.yaml.
#
# Stages (set a flag to false to skip a stage):
#   climatology     k/3 forecasts for each tercile, then their wtd_mse and lat_lon_mse
#   model_metrics   wtd_mse and lat_lon_mse for the models (run_pbc_cumulus.sh already does this)
#   rpss            rpss.py and lat_lon_rpss.py, climatology first
#   compare         compare_rpss.py: RPS and RPSS on the common dates, overall and by year
run_climatology=true
run_model_metrics=false
run_rpss=true
run_compare=true

horizon=${1:?"usage: $0 <horizon: 15 or 22> [target_dates, default std_cumulus_test]"}
target_dates=${2:-std_cumulus_test}
f_vals=(f1 f2)

cd "$( dirname "$0" )/../.."
export PYTHONPATH=src
failed=()

stage() { echo; echo "== $(date -u '+%Y-%m-%d %H:%M:%S') | $*"; }
run() { echo "+ $*"; "$@" || { echo "FAILED: $*"; failed+=("$*"); }; }

models=(cumulus proj_tuned_cumuluspp proj_perpp_cumulus pbc_cumulus)
declare -A submodel=(
    [climatology]=climatology
    [cumulus]=cumulus
    [proj_tuned_cumuluspp]=proj_tuned_cumuluspp_on_years3_marginNone
    [proj_perpp_cumulus]=proj_perpp_cumulus-yearsall_marginNone_clim20
    [pbc_cumulus]=pbc_cumulus-yearsall_marginNone_equal
)

echo "pbc_cumulus evaluation: horizon $horizon, target dates $target_dates"

if [ "$run_climatology" = true ]; then
    stage "climatology forecasts and metrics"
    for f in "${f_vals[@]}"; do
        run python src/models/climatology/batch_predict.py imerg-${f}_pr $horizon -t $target_dates
        run python src/models/batch_metrics.py imerg-${f}_pr $horizon -mn climatology -sn climatology \
            -t $target_dates -m wtd_mse lat_lon_mse
    done
fi

if [ "$run_model_metrics" = true ]; then
    # Each batch_metrics run needs about 15 GB, so the 4 models of one tercile run side by side
    stage "model metrics (wtd_mse, lat_lon_mse)"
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

if [ "$run_rpss" = true ]; then
    stage "RPS and RPSS (climatology first)"
    for model in climatology "${models[@]}"; do
        run python src/models/rpss.py imerg-pr $horizon -mn $model -sn ${submodel[$model]} -t $target_dates
        run python src/models/lat_lon_rpss.py imerg-pr $horizon -mn $model -sn ${submodel[$model]} -t $target_dates
    done
fi

if [ "$run_compare" = true ]; then
    stage "RPSS on common dates"
    pairs=()
    for model in "${models[@]}"; do pairs+=("$model:${submodel[$model]}"); done
    run python src/models/compare_rpss.py imerg-pr $horizon -t $target_dates -m "${pairs[@]}"
fi

if [ ${#failed[@]} -gt 0 ]; then
    echo; echo "FAILED steps (${#failed[@]}):"; printf '  %s\n' "${failed[@]}"
    exit 1
fi
echo; echo "Evaluation finished for horizon $horizon"
