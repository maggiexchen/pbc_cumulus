# ---
# jupyter:
#   jupytext:
#     cell_metadata_filter: -all
#     custom_cell_magics: kql
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.11.2
#   kernelspec:
#     display_name: aiwqd
#     language: python
#     name: python3
# ---

# %%
"""
Generates CDF indicator datasets (f1, f2) by comparing IMERG weekly precipitation to the
corresponding IMERG terciles, as era5-cdf.py does for ERA5 and its quintiles.
Saves each CDF level as a separate Zarr file: imerg-f1_pr and imerg-f2_pr.

Reads the PBC-ready copies made by imerg_pbc_ready.py (see CUMULUS.md):
  data/imerg-pr.zarr        pr(time, latitude, longitude)
  data/imerg-terciles.zarr  pr(time, quantile, latitude, longitude)
Both are labelled by the first day of the week, like the ERA5 files, so the outputs are too.

fk = 1 where the weekly total is strictly below the k-th tercile, 0 where it is not, and NaN
only where the total or the tercile is missing. Only weeks in both inputs are kept.

The totals and terciles are not floored or masked, so the indicators can be reproduced from the
IMERG data as it is. Dry cells are handled in the scoring mask instead. As a diagnostic, the
script saves the share of cell-weeks with dry terciles (exactly 0, or below DRY_W mm per week)
to data/imerg-dry-stats_pr.json, which helps choose the weekly threshold W for that mask.

Example usage:
  python src/data/datasets/imerg-cdf.py
"""
import json
import os
import xarray as xr
import numpy as np
from utils.data_io import DATA_DIR, load_data, save_data
from utils.timing import tic, toc

MEASUREMENT = "pr"
DRY_W = 1.0  # mm per week; only for the dry-share diagnostic, see the docstring

# %%
# Load IMERG data and terciles
print(f"Loading IMERG data and terciles")
imerg = load_data(f"imerg-{MEASUREMENT}")
terciles = load_data(f"imerg-terciles")

# %%
# Get dates overlap between IMERG data and terciles
common_times = np.intersect1d(imerg.time.values, terciles.time.values)
if len(common_times) == 0:
    raise ValueError("imerg-pr and imerg-terciles have no weeks in common")
print(f"Using {len(common_times)} week(s) from {str(common_times[0])[:10]} to {str(common_times[-1])[:10]}")
var_imerg = imerg[MEASUREMENT].sel(time=common_times).load()
var_terciles = terciles[MEASUREMENT].sel(time=common_times)

# Grids need to match exactly
xr.align(var_imerg, var_terciles.isel(quantile=0, drop=True), join="exact")

# %%
# Diagnostic only (nothing is masked): save the shares of cell-weeks with dry terciles
lower = var_terciles.isel(quantile=0, drop=True).load()
upper = var_terciles.isel(quantile=-1, drop=True).load()
valid = lower.notnull() & upper.notnull()
def share(cond):
    return round(100 * float(cond.where(valid).mean()), 2)
dry_stats = {
    "description": "Percent of cell-weeks (where both terciles are present) with dry terciles; "
                   "diagnostic only, nothing is masked in the indicators",
    "dry_w_mm_per_week": DRY_W,
    "first_week": str(common_times[0])[:10],
    "last_week": str(common_times[-1])[:10],
    "n_weeks": len(common_times),
    "n_cell_weeks": int(valid.sum()),
    "pct_both_terciles_eq_0": share((lower == 0) & (upper == 0)),
    "pct_lower_tercile_eq_0": share(lower == 0),
    "pct_lower_tercile_gt_0_lt_w": share((lower > 0) & (lower < DRY_W)),
    "pct_upper_tercile_lt_w": share(upper < DRY_W),
}
stats_path = os.path.join(DATA_DIR, f"imerg-dry-stats_{MEASUREMENT}.json")
with open(stats_path, "w") as f:
    json.dump(dry_stats, f, indent=2)
print(f"Saved dry-tercile stats to {stats_path}")
del lower, upper, valid

# %%
# Compare each week to each tercile, then save each indicator
cdf_levels = [f"f{i}_{MEASUREMENT}" for i in range(1, terciles.sizes["quantile"] + 1)]
for i, label in enumerate(cdf_levels):
    print(f"Computing {label}...")
    tic()
    tercile = var_terciles.isel(quantile=i, drop=True).load()
    fk = (var_imerg < tercile).astype("float32")
    fk = fk.where(var_imerg.notnull() & tercile.notnull())
    toc()

    ds = xr.Dataset({label: fk})
    ds.attrs.update(
        description=f"1 where the IMERG weekly total is strictly below tercile {i + 1}, "
                    "0 where it is not, NaN where either is missing; no dry floor or mask",
        time_convention=imerg.attrs.get("time_convention", "time = first day of the 7-day week"),
    )
    for var in ds.variables.values():
        var.encoding = {}  # drop the inherited zarr encoding, which zarr 3 may reject
    print(f"Rechunking {label}...")
    ds = ds.chunk({"latitude": 1, "longitude": -1, "time": -1})
    print(f"Saving {label}...")
    tic()
    save_data(ds, f"imerg-{label}")
    toc()
    del tercile, fk, ds
