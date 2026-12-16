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
# Generate and save a fixed climatology of terciles from IMERG 0.25 degree weekly precipitation
#
# For each calendar day (month-day), pools that day and the days 2 and 4 either side
# (as in AI_WQ_package's complete_20yr_quintiles and era5-percentiles.py) from every
# year of the input period, and takes the 1/3 and 2/3 quantiles of the pool. Unlike
# the ERA5 quintiles, which use a rolling 20 years before each date, the thresholds
# are the same for every year, so they can be used for any date.
#
# Args:
#     input_path (str): Path to the IMERG 7-day accumulated precipitation zarr store;
#       defaults to DEFAULT_INPUT_PATH below.
#     output_id (str): Identifier of the output dataset, saved by save_data to
#       <data_dir>/<output_id>.zarr; defaults to "imerg-terciles".
#     start_date, end_date (str, YYYY-MM-DD): Climatology period; defaults to all the input.
#
# Example usage: python src/data/datasets/imerg-terciles.py
# Example usage: python src/data/datasets/imerg-terciles.py <input_path> imerg-terciles-1998-2020 1998-01-01 2020-12-31
# Output: variable total_precipitation_7d_acc with dims (quantile, time, latitude, longitude),
#   quantile = [1/3, 2/3], and one time per calendar day (366), dated in the leap year 2000.
#   Look up a date by its month and day, e.g. terciles.sel(time=to_clim_time(dates)),
#   with to_clim_time from utils.climatology.
#   Latitude and longitude sorted ascending, longitude in [0, 360) to match ERA5.
#
# Dates are end of week: like the input's valid_time, each time labels the 7 days that
#   end at its midnight (UTC), so week start = time - 7 days. For example 01-08 holds the
#   terciles of 1-7 January totals. The ERA5 datasets label weeks by their start instead.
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
from utils.climatology import CLIM_YEAR
import sys
import xarray as xr
import numpy as np
import pandas as pd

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


def fixed_clim_quantiles(da, quantiles, date_window=[-4, -2, 0, 2, 4]):
    '''Climatological quantiles for each calendar day, pooling all years of da.

    For each month-day, takes the values on that day and at the date_window offsets in
    every year, keeping only dates within da (so the first and last days of the period
    contribute fewer values). 29 February uses 28 February as its centre in non-leap
    years. For non-daily input, each pooled date is matched to the nearest timestep,
    counting each timestep once.

    Args:
        da - DataArray with a time dimension, already aggregated to weekly totals.
        quantiles (list of float) - quantile levels, e.g. [1/3, 2/3].
        date_window (list of int) - day offsets to sample around each day.

    Return: DataArray with dims (quantile, time, ...), time = the 366 days of CLIM_YEAR.'''
    times = pd.DatetimeIndex(da["time"].values)
    step = pd.Series(times).diff().median()
    daily = step == pd.Timedelta(days=1)
    print(f"Input timestep: {step} ({'daily' if daily else 'non-daily: matching nearest timestep'})")
    years = range(times[0].year, times[-1].year + 1)
    clim_days = pd.date_range(f"{CLIM_YEAR}-01-01", f"{CLIM_YEAR}-12-31", freq="D")
    print(f"Computing quantiles for {len(clim_days)} calendar days from {years[0]}-{years[-1]}")

    results = []
    for clim_day in clim_days:
        if clim_day.day == 1:
            print(clim_day.strftime("%B"))
        centres = []
        for year in years:
            try:
                centres.append(pd.Timestamp(year, clim_day.month, clim_day.day))
            except ValueError:  # 29 February in a non-leap year
                centres.append(pd.Timestamp(year, 2, 28))
        pool_dates = pd.DatetimeIndex(
            [c + pd.Timedelta(days=offset) for c in centres for offset in date_window]
        )
        pool_dates = pool_dates[(pool_dates >= times[0] - step / 2) & (pool_dates <= times[-1] + step / 2)]
        if daily:
            pool = da.sel(time=pool_dates[pool_dates.isin(times)])
        else:
            pool = da.sel(time=pool_dates, method="nearest", tolerance=step / 2)
            _, unique_idx = np.unique(pool["time"].values, return_index=True)
            pool = pool.isel(time=np.sort(unique_idx))
        q = pool.quantile(q=quantiles, dim="time").astype("float32")
        results.append(q.assign_coords(time=clim_day))

    out = xr.concat(results, dim="time").transpose("quantile", "time", ...)
    out.attrs.update(
        description="Fixed climatological quantiles for each calendar day; time is dated in "
                    f"{CLIM_YEAR} and only its month and day are meaningful",
        time_convention="end of week: time labels the 7 days ending at its midnight (UTC), "
                        "so week start = time - 7 days",
        climatology_period=f"{times[0].date()} to {times[-1].date()}",
        date_window_days=str(list(date_window)),
    )
    return out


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
imerg_terciles = fixed_clim_quantiles(imerg, TERCILES)
del imerg

# %%
# Chunk by quantile and latitude; leave other dimensions unchunked
imerg_terciles = imerg_terciles.to_dataset().chunk({"quantile": 1, "latitude": 1, "longitude": -1, "time": -1})

# %%
# Save the terciles dataset
print(f"Saving terciles dataset as {output_id}...")
save_data(imerg_terciles, output_id)
