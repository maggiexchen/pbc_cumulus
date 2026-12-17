"""Write PBC-ready IMERG files from Maggie's shared IMERG products.

Reads (unchanged, shared with evaluation):
  - weekly totals:  total_precipitation_7d_acc(valid_time, latitude, longitude), mm,
                    valid_time = the midnight after each 7-day window (1-7 Jan -> 8 Jan)
  - terciles:       total_precipitation_7d_acc(quantile, time, latitude, longitude),
                    fixed 1998-2020 climatology, time = 366 calendar days dated in 2000,
                    indexed by the same end-of-week label as the weekly totals

Writes, in PBC's layout (as era5-pr / era5-quintiles), by default to
/mnt/postprocessing/pbc/data (PBC's data/ folder, shared on the datastore):
  <out-dir>/imerg-pr.zarr        pr(time, latitude, longitude)
  <out-dir>/imerg-terciles.zarr  pr(time, quantile, latitude, longitude)
  with time = FIRST day of the 7-day week, real daily dates, latitude ascending,
  longitude in [0, 360) ascending, float32, mm, cropped to a lat/lon box.

The terciles are only relabelled, not recomputed: the threshold for a week starting on
day s is Maggie's threshold for the calendar day of s + 7 days (its end label). Her
+/-2 and +/-4 day pooling shifts with it, so the values equal a start-dated
recomputation (apart from a negligible 29 February edge case).

Example (inside the Docker session, with italynorthdata mounted read-write at /mnt):
  python src/data/datasets/imerg_pbc_ready.py \
      --lat-min -35 --lat-max 38 --lon-min -20 --lon-max 52
"""
import argparse
import os

import numpy as np
import pandas as pd
import xarray as xr

ROOT = "/mnt/postprocessing"
WEEKLY = f"{ROOT}/imerg-fr/0p25/weekly/total_precipitation_7d_acc.zarr"
TERCILES = f"{ROOT}/imerg-fr/0p25/weekly/terciles/imerg-terciles-1998-2020.zarr"
VAR_IN = "total_precipitation_7d_acc"
WEEK = pd.Timedelta(days=7)  # end label (midnight after) -> first day of the week
CLIM_YEAR = 2000

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--weekly", default=WEEKLY)
p.add_argument("--terciles", default=TERCILES)
p.add_argument("--out-dir", default=f"{ROOT}/pbc/data")
p.add_argument("--start", default="2001-01-01", help="first week start for the terciles")
p.add_argument("--end", default="2025-01-31", help="last week start for the terciles")
p.add_argument("--lat-min", type=float, required=True)
p.add_argument("--lat-max", type=float, required=True)
p.add_argument("--lon-min", type=float, required=True, help="degrees east, -180..360")
p.add_argument("--lon-max", type=float, required=True, help="degrees east, -180..360")
p.add_argument("--overwrite", action="store_true")
a = p.parse_args()


def standardise(da):
    """Rename dims, put longitude in [0, 360), sort latitude and longitude ascending."""
    da = da.rename({k: v for k, v in {"lat": "latitude", "lon": "longitude"}.items() if k in da.dims})
    da = da.assign_coords(longitude=da["longitude"] % 360)
    return da.sortby("latitude").sortby("longitude")


def crop(da):
    """Crop to the box. A box crossing 0 degrees (e.g. -20 to 52) is two slices in 0-360."""
    lo, hi = a.lon_min % 360, a.lon_max % 360
    lon = da["longitude"]
    keep = (lon >= lo) & (lon <= hi) if lo <= hi else (lon >= lo) | (lon <= hi)
    da = da.sel(latitude=slice(a.lat_min, a.lat_max)).isel(longitude=np.flatnonzero(keep.values))
    if da.sizes["latitude"] == 0 or da.sizes["longitude"] == 0:
        raise ValueError("The box selects no grid cells; check the bounds")
    return da


def to_clim_time(dates):
    """Same month and day in CLIM_YEAR (a leap year), as in imerg-terciles.py."""
    dates = pd.DatetimeIndex(dates)
    return pd.to_datetime(pd.DataFrame({"year": CLIM_YEAR, "month": dates.month, "day": dates.day}))


def save(ds, name):
    path = os.path.join(a.out_dir, f"{name}.zarr")
    if os.path.exists(path) and not a.overwrite:
        raise FileExistsError(f"{path} exists; pass --overwrite to replace it")
    os.makedirs(a.out_dir, exist_ok=True)
    for v in ds.variables.values():
        v.encoding.clear()  # drop the source chunking so to_zarr uses the chunks below
    ds.to_zarr(path, mode="w")
    print(f"Saved {path}\n{ds}")


common_attrs = {
    "time_convention": "time = first day of the 7-day week (source valid_time minus 7 days)",
    "units": "mm",
    "source": "GPM IMERG Final Run, 0.25 degree, weekly totals by Maggie's conversion script",
    "crop": f"latitude {a.lat_min} to {a.lat_max}, longitude {a.lon_min} to {a.lon_max}",
}

# 1. Weekly totals -> imerg-pr (all available weeks, relabelled to their first day)
weekly = xr.open_zarr(a.weekly)[VAR_IN]
print(f"Weekly units attribute: {weekly.attrs.get('units', 'none')} (assumed mm)")
weekly = crop(standardise(weekly.rename(valid_time="time")))
weekly = weekly.assign_coords(time=weekly["time"] - WEEK).transpose("time", "latitude", "longitude")
pr = weekly.astype("float32").rename("pr").to_dataset()
pr["pr"].attrs = {"description": "IMERG 7-day precipitation total", "units": "mm"}
pr.attrs = dict(common_attrs)
save(pr.chunk({"time": -1, "latitude": 1, "longitude": -1}), "imerg-pr")

# 2. Terciles -> imerg-terciles (real daily week starts, each with its calendar day's thresholds)
terc = crop(standardise(xr.open_zarr(a.terciles)[VAR_IN]))
starts = pd.date_range(a.start, a.end, freq="D")
picked = terc.sel(time=to_clim_time(starts + WEEK).values)  # end label = start + 7 days
picked = picked.assign_coords(time=starts.values).transpose("time", "quantile", "latitude", "longitude")
q = picked.astype("float32").rename("pr").to_dataset()
q["pr"].attrs = {"description": "IMERG weekly precipitation terciles", "units": "mm"}
q.attrs = dict(common_attrs, climatology="fixed 1998-2020, pooled over +/-2 and +/-4 days",
               lookup="threshold for week start s = source calendar day of s + 7 days")
save(q.chunk({"time": -1, "quantile": 1, "latitude": 1, "longitude": -1}), "imerg-terciles")
