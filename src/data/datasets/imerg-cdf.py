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
corresponding IMERG climatological terciles, as era5-cdf.py does for ERA5 and its quintiles.
Saves each CDF level as a separate Zarr file: imerg-f1_pr and imerg-f2_pr.

Reads the PBC-ready copies made by imerg_pbc_ready.py (see CUMULUS.md):
  data/imerg-pr.zarr        pr(time, latitude, longitude)
  data/imerg-terciles.zarr  pr(time, quantile, latitude, longitude)
Both are labelled by the first day of the week, like the ERA5 files, so the outputs are too.

fk = 1 where the weekly total is below the k-th tercile, 0 where it is not, and NaN where the
total or the tercile is missing. Only weeks in both inputs are kept.

Dry threshold (DRY_THRESHOLD, mm per week):
  - Totals and terciles below it count as dry and are set to 0 before comparing, so very
    small totals, mostly noise in the satellite estimate, are not ranked against each other.
    A dry week where the lower tercile is also dry therefore counts as normal, not below.
  - Where the upper tercile is below it (at least two thirds of past weeks were dry), the
    tercile categories are not meaningful: f1 and f2 are NaN for that cell and week.

Example usage:
  python src/data/datasets/imerg-cdf.py
"""
import xarray as xr
import numpy as np
from utils.data_io import load_data, save_data
from utils.timing import tic, toc

MEASUREMENT = "pr"
DRY_THRESHOLD = 1.0  # mm per week; see the docstring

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
# Apply the dry threshold: dry totals become 0, and cells whose upper tercile is dry are masked
dry_mask = (var_terciles.isel(quantile=-1, drop=True) < DRY_THRESHOLD).load()
print(f"Dry threshold {DRY_THRESHOLD} mm/week: masking {100 * float(dry_mask.mean()):.1f}% of cell-weeks "
      "where the upper tercile is below it")
var_imerg = var_imerg.where(~(var_imerg < DRY_THRESHOLD), 0)

# %%
# Compare each week to each tercile, then save each indicator
cdf_levels = [f"f{i}_{MEASUREMENT}" for i in range(1, terciles.sizes["quantile"] + 1)]
for i, label in enumerate(cdf_levels):
    print(f"Computing {label}...")
    tic()
    tercile = var_terciles.isel(quantile=i, drop=True).load()
    tercile = tercile.where(~(tercile < DRY_THRESHOLD), 0)
    fk = (var_imerg < tercile).astype("float32")
    fk = fk.where(var_imerg.notnull() & tercile.notnull() & ~dry_mask)
    toc()

    ds = xr.Dataset({label: fk})
    ds.attrs.update(
        description=f"1 where the IMERG weekly total is below tercile {i + 1}, "
                    "0 where it is not, NaN where either is missing or the cell is dry",
        dry_threshold=f"{DRY_THRESHOLD} mm per week: totals and terciles below it are set to 0, "
                      "and cells whose upper tercile is below it are NaN",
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
