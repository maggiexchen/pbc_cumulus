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
# Generate and save climatological terciles from IMERG 0.25 degree weekly precipitation
#
# Uses the same 20-year climatology method as AI_WQ_package's complete_20yr_quintiles
# (and era5-percentiles.py): for each target date, pool the previous 20 years at day
# offsets of -4, -2, 0, +2, +4 and take quantiles over that pool. AI_WQ_package's
# function only produces quintiles, so it is modified here for terciles.
#
# Args:
#     input_path (str): Path to the IMERG 7-day accumulated precipitation zarr store;
#       defaults to DEFAULT_INPUT_PATH below.
#     output_id (str): Identifier of the output dataset, saved by save_data to
#       <data_dir>/<output_id>.zarr; defaults to "imerg-terciles".
#     start_date, end_date (str, YYYY-MM-DD): Optional range of input data to use;
#       defaults to all of it. Terciles come out for dates from about 20 years after
#       start_date to about a year after end_date.
#
# Example usage: python src/data/datasets/imerg-terciles.py
# Example usage: python src/data/datasets/imerg-terciles.py <input_path> imerg-terciles-1998-2020 1998-01-01 2020-12-31
# Output: variable total_precipitation_7d_acc with dims (quantile, time, latitude, longitude), quantile = [1/3, 2/3],
#   latitude and longitude sorted ascending, longitude in [0, 360) to match ERA5.
import os
from utils.notebook import isnotebook
if isnotebook():
    # Change to aiwq working directory
    home_dir = os.path.expanduser("~")
    os.chdir(os.path.join(home_dir, "aiwq"))
    # Autoreload packages that are modified
    get_ipython().run_line_magic('load_ext', 'autoreload')
    get_ipython().run_line_magic('autoreload', '2')
from utils.data_io import save_data
import sys
import xarray as xr
import numpy as np
import pandas as pd
from dateutil.relativedelta import relativedelta

DEFAULT_INPUT_PATH = "/mnt/postprocessing/imerg-fr/0p25/weekly/total_precipitation_7d_acc.zarr"
DEFAULT_OUTPUT_ID = "imerg-terciles"
TERCILES = [1 / 3, 2 / 3]
VAR_NAME = "total_precipitation_7d_acc"

# %%
# Parse arguments
input_path = sys.argv[1] if len(sys.argv) > 1 and not isnotebook() else DEFAULT_INPUT_PATH
output_id = sys.argv[2] if len(sys.argv) > 2 and not isnotebook() else DEFAULT_OUTPUT_ID
start_date = sys.argv[3] if len(sys.argv) > 3 and not isnotebook() else None
end_date = sys.argv[4] if len(sys.argv) > 4 and not isnotebook() else None
print(f"Generating IMERG terciles from {input_path} ({start_date or 'start'} to {end_date or 'end'}); output id {output_id}")


def standardise_imerg(ds):
    '''Return the VAR_NAME DataArray with dims time, latitude, longitude,
    longitude in [0, 360) and all dims sorted ascending, as in the ERA5 datasets.'''
    da = ds[VAR_NAME]
    print(f"Using variable '{VAR_NAME}' (units: {da.attrs.get('units', 'unknown')})")

    # Standardise coordinate names
    rename = {"lat": "latitude", "lon": "longitude", "valid_time": "time"}
    da = da.rename({k: v for k, v in rename.items() if k in da.dims or k in da.coords})
    missing = {"time", "latitude", "longitude"} - set(da.dims)
    if missing:
        raise ValueError(f"Missing dimensions {missing}; dimensions are {da.dims}")
    extra = set(da.dims) - {"time", "latitude", "longitude"}
    if extra:
        raise ValueError(f"Unexpected dimensions {extra}; select or squeeze them first")

    # Longitude to [0, 360) to match ERA5
    da = da.assign_coords(longitude=da["longitude"] % 360)
    return da.sortby(["time", "latitude", "longitude"]).transpose("time", "latitude", "longitude")


def complete_20yr_quantiles(da, quantiles, date_window=[-4, -2, 0, 2, 4]):
    '''20-year climatological quantiles of weekly-aggregated data.
    Adapted from complete_20yr_percentiles in era5-percentiles.py.

    Daily input gives daily output; coarser input (e.g. weekly) gives output at its own
    timesteps, matching each sampled date to the nearest timestep.

    Args:
        da - DataArray with a time dimension, already aggregated to weekly totals.
        quantiles (list of float) - quantile levels, e.g. [1/3, 2/3].
        date_window (list of int) - day offsets to sample around each date.

    Return: DataArray with dims (quantile, time, ...).'''
    times = pd.DatetimeIndex(da["time"].values)
    step = pd.Series(times).diff().median()
    daily = step == pd.Timedelta(days=1)
    print(f"Input timestep: {step} ({'daily' if daily else 'non-daily: matching nearest timestep'})")

    # First date with a full 20-year history (as in AI_WQ_package), and last date usable
    first_clim_ts = times[0] + relativedelta(years=20) + relativedelta(days=float(date_window[-1]))
    end_clim_ts = times[-1] + relativedelta(years=1) - relativedelta(days=float(date_window[-1]))
    if daily:
        target_dates = pd.date_range(first_clim_ts, end_clim_ts, freq="D")
    else:
        target_dates = times[(times >= first_clim_ts) & (times <= end_clim_ts)]
    if len(target_dates) == 0:
        raise ValueError(f"Data from {times[0]} to {times[-1]} is too short for a 20-year climatology")
    print(f"Computing quantiles for {target_dates[0].date()} to {target_dates[-1].date()} ({len(target_dates)} dates)")

    results = []
    for date in target_dates:
        if (date.day == 1 and date.month == 1) or date == target_dates[0]:
            print(date.year)
        pool_dates = [
            date + relativedelta(years=year_change) + relativedelta(days=float(day_change))
            for year_change in np.arange(-20, 0)
            for day_change in date_window
        ]
        if daily:
            pool = da.sel(time=pool_dates)
        else:
            pool = da.sel(time=pool_dates, method="nearest", tolerance=step / 2)
            _, unique_idx = np.unique(pool["time"].values, return_index=True)
            pool = pool.isel(time=np.sort(unique_idx))
        q = pool.quantile(q=quantiles, dim="time").astype("float32")
        results.append(q.assign_coords(time=date))

    return xr.concat(results, dim="time").transpose("quantile", "time", ...)


# %%
# Load IMERG data
print(f"Loading IMERG data from {input_path}")
imerg = standardise_imerg(xr.open_zarr(input_path, decode_timedelta=True))
imerg = imerg.sel(time=slice(start_date, end_date)).load()
print(f"Using input from {str(imerg.time.values[0])[:10]} to {str(imerg.time.values[-1])[:10]}")
n_nan_steps = int(imerg.isnull().any(dim=["latitude", "longitude"]).sum())
if n_nan_steps:
    print(f"Warning: {n_nan_steps} timesteps contain NaNs; quantiles skip NaNs")

# %%
# Compute climatological terciles
print("Computing climatological terciles...")
imerg_terciles = complete_20yr_quantiles(imerg, TERCILES)
del imerg

# %%
# Chunk by quantile and latitude; leave other dimensions unchunked
imerg_terciles = imerg_terciles.to_dataset().chunk({"quantile": 1, "latitude": 1, "longitude": -1, "time": -1})

# %%
# Save the terciles dataset
print(f"Saving terciles dataset as {output_id}...")
save_data(imerg_terciles, output_id)
