# %%
"""
Compares models by RPSS on exactly the same target dates.

rpss.py scores each model against climatology on the dates that model and climatology share,
so two models with slightly different dates (e.g. one missing date) are not compared like for
like. This script reads the RPS series that rpss.py saved for each model, keeps only the dates
that every model and climatology have, and reports mean RPS and RPSS overall and by year. It
also lists the dates each model lacks. The table is printed and saved as CSV next to the metrics.

Example usage:
  python src/models/compare_rpss.py imerg-pr 15 -t std_cumulus_test \
    -m cumulus:cumulus \
       proj_tuned_cumuluspp:proj_tuned_cumuluspp_on_years3_marginNone \
       proj_perpp_cumulus:proj_perpp_cumulus-yearsall_marginNone_clim20 \
       pbc_cumulus:pbc_cumulus-yearsall_marginNone_equal

Positional args:
  deterministic gt_id: e.g. imerg-pr
  horizon: 15 or 22

Named args:
  --target_dates (-t): the target dates rpss.py was run with (default: std_cumulus_test)
  --models (-m): space-separated model:submodel pairs
  --metric_suffix (-ms): RPS suffixes from rpss.py -ms (e.g. "" _w0p1 _w0p25), one table each plus an
    overview of RPSS against the dry mask (default: the standard mask only)

Drizzle sensitivity example (after batch_metrics.py -w and rpss.py -ms):
  python src/models/compare_rpss.py imerg-pr 15 -m cumulus:cumulus pbc_cumulus:pbc_cumulus-yearsall_marginNone_equal \
    -ms "" _w0p1 _w0p25 _w0p5 _w1
"""

# %%
import os
from argparse import ArgumentParser
import pandas as pd
import xarray as xr

parser = ArgumentParser()
parser.add_argument("pos_vars", nargs="*")  # deterministic gt_id, horizon
parser.add_argument('--target_dates', '-t', default='std_cumulus_test')
parser.add_argument('--models', '-m', nargs="+", required=True)
parser.add_argument('--metric_suffix', '-ms', nargs="+", default=[""],
                    help="RPS suffixes from rpss.py -ms, e.g. _w0p1 _w0p25; several give one table each "
                         "plus a summary of RPSS against W (default: none, the standard dry mask)")
args, opt = parser.parse_known_args()
gt_id, horizon = args.pos_vars[0], args.pos_vars[1]
target_dates = args.target_dates
task = f"{gt_id}_{horizon}"


def load_rps(model, submodel, suffix=""):
    path = f"eval/metrics/{model}/submodel_forecasts/{submodel}/{task}/rps{suffix}-{task}-{target_dates}.zarr"
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found; run rpss.py for {model} first")
    return xr.open_zarr(path)['rps'].load().to_series()


pairs = [("climatology", "climatology")] + [tuple(m.split(":", 1)) for m in args.models]
model_names = [model for model, _ in pairs[1:]]
out_dir = f"eval/metrics/compare_rpss/{task}"
os.makedirs(out_dir, exist_ok=True)
pd.set_option("display.width", 200)


def summary(df):
    mean_rps = df.mean()
    return pd.DataFrame({"mean_rps": mean_rps, "rpss": 1 - mean_rps / mean_rps["climatology"]})


rpss_by_suffix = {}
for suffix in args.metric_suffix:
    label = suffix.lstrip("_") or "standard mask"
    print(f"\n######## {label}")
    rps = pd.DataFrame({model: load_rps(model, submodel, suffix) for model, submodel in pairs})

    # Dates a model lacks that another model has (climatology covers every day, so it is left out)
    model_dates = rps[model_names].dropna(how="all")
    for model in model_names:
        missing = model_dates.index[model_dates[model].isna()]
        if len(missing) > 0:
            shown = ", ".join(d.strftime('%Y-%m-%d') for d in missing[:10])
            print(f"{model} lacks {len(missing)} of {len(model_dates)} forecast dates: {shown}{' ...' if len(missing) > 10 else ''}")

    common = rps.dropna()
    print(f"Scoring {len(common)} common dates ({common.index.min():%Y-%m-%d} to {common.index.max():%Y-%m-%d})")

    table = summary(common)
    table.insert(0, "n_dates", len(common))
    by_year = pd.concat({year: summary(group)["rpss"] for year, group in common.groupby(common.index.year)}, axis=1)
    by_year.columns = [f"rpss_{year}" for year in by_year.columns]
    table = table.join(by_year)
    by_month = pd.concat({month: summary(group)["rpss"] for month, group in common.groupby(common.index.month)}, axis=1)
    by_month.columns = [f"m{month:02d}" for month in by_month.columns]

    print(f"\nRPSS against climatology, {task}, {target_dates}, {label}:\n")
    print(table.round(4).to_string())
    print(f"\nRPSS by target month:\n")
    print(by_month.round(3).to_string())

    out_file = os.path.join(out_dir, f"compare_rpss{suffix}-{task}-{target_dates}.csv")
    table.join(by_month).to_csv(out_file)
    print(f"\nSaved to {out_file}")
    rpss_by_suffix[label] = table["rpss"]

if len(rpss_by_suffix) > 1:
    overview = pd.DataFrame(rpss_by_suffix).drop(index="climatology")
    if "cumulus" in overview.index and "pbc_cumulus" in overview.index:
        overview.loc["pbc_cumulus - cumulus"] = overview.loc["pbc_cumulus"] - overview.loc["cumulus"]
    print(f"\n######## RPSS against the dry mask, {task}, {target_dates}:\n")
    print(overview.round(4).to_string())
    mask_kind = "lower" if any("_lower" in sfx for sfx in args.metric_suffix) else "both"
    out_file = os.path.join(out_dir, f"compare_rpss_by_mask_{mask_kind}-{task}-{target_dates}.csv")
    overview.to_csv(out_file)
    print(f"\nSaved to {out_file}")
