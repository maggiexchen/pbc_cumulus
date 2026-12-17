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
Turns Cumulus weekly hindcast members into IMERG tercile probabilities, saved as
cumulus-f1_pr and cumulus-f2_pr with fk_pr(issuance_date, lead, latitude, longitude).

fk is the fraction of members below IMERG tercile k for the target week. Lead 15 is week 3
(days 15-21) and lead 22 is week 4 (days 22-28); the week starts on issuance_date + lead - 1.
The grid and the dry threshold are the same as in imerg-cdf.py.

Example usage:
  python src/data/datasets/cumulus-cdf.py [--input <zarr>] [--overwrite]
"""
import argparse
import numpy as np
import pandas as pd
import xarray as xr
from utils.data_io import load_data, save_data, get_zarr_store_path, DATA_DIR
from utils.timing import tic, toc

DEFAULT_INPUT = ("/mnt/postprocessing/gratis-czajkowski-era5/0p25/weekly/"
                 "total_precipitation_7d_acc_imerg.zarr")
INPUT_VARIABLE = "total_precipitation_7d_acc_imerg"
MEASUREMENT = "pr"
WEEKS = [3, 4]
DRY_THRESHOLD = 1.0  # mm per week; must match imerg-cdf.py

parser = argparse.ArgumentParser()
parser.add_argument("--input", default=DEFAULT_INPUT, help="Cumulus weekly hindcast zarr")
parser.add_argument("--batch-size", type=int, default=20,
                    help="issuance dates read and written per step")
parser.add_argument("--overwrite", action="store_true",
                    help="rewrite the output stores; otherwise resume after the last saved date")
args = parser.parse_args()

# %%
print(f"Opening {args.input}")
cumulus = xr.open_zarr(args.input, decode_timedelta=True)[INPUT_VARIABLE]
cumulus = cumulus.sel(week=WEEKS)
terciles = load_data("imerg-terciles")[MEASUREMENT]
num_levels = terciles.sizes["quantile"]
labels = [f"f{k}_{MEASUREMENT}" for k in range(1, num_levels + 1)]

# Restrict members to the tercile grid; exact matches only, so a grid mismatch fails here
cumulus = cumulus.sel(latitude=terciles.latitude, longitude=terciles.longitude)
xr.align(cumulus.isel(init_time=0, week=0, ensemble_member=0, drop=True),
         terciles.isel(time=0, quantile=0, drop=True), join="exact")

# Target week start for each (init_time, week): first day of the 7 days ending at valid_time
leads_days = [(w - 1) * 7 + 1 for w in WEEKS]  # 15, 22
init_times = pd.DatetimeIndex(cumulus.init_time.values)
targets = {w: init_times + pd.Timedelta(days=lead - 1) for w, lead in zip(WEEKS, leads_days)}
# Check the convention against the stored valid_time
valid = pd.DatetimeIndex(cumulus.valid_time.sel(week=WEEKS[0]).values)
if not (valid - pd.Timedelta(days=7) == targets[WEEKS[0]]).all():
    raise ValueError("valid_time does not match init_time + 7 * week; check the input convention")

# Keep issuance dates whose target weeks all have terciles
tercile_times = pd.DatetimeIndex(terciles.time.values)
keep = np.logical_and.reduce([targets[w].isin(tercile_times) for w in WEEKS])
init_times = init_times[keep]
print(f"{len(init_times)} issuance dates with terciles, "
      f"{init_times[0]:%Y-%m-%d} to {init_times[-1]:%Y-%m-%d}")

# Resume after the last saved issuance date unless overwriting
first_store = get_zarr_store_path(DATA_DIR, f"cumulus-{labels[0]}")
mode = "w"
if not args.overwrite and first_store.exists():
    saved = pd.DatetimeIndex(xr.open_zarr(first_store).issuance_date.values)
    init_times = init_times[init_times > saved.max()]
    mode = "a"
    print(f"Resuming after {saved.max():%Y-%m-%d}: {len(init_times)} issuance dates left")

# %%
terciles = terciles.load()
lead_coord = pd.to_timedelta(leads_days, unit="D")
for start in range(0, len(init_times), args.batch_size):
    batch = init_times[start:start + args.batch_size]
    print(f"Issuance dates {batch[0]:%Y-%m-%d} to {batch[-1]:%Y-%m-%d}")
    tic()
    members = cumulus.sel(init_time=batch).load()
    members = members.where(~(members < DRY_THRESHOLD), 0)
    out = {label: [] for label in labels}
    for w in WEEKS:
        week_members = members.sel(week=w, drop=True)
        # Tercile of each issuance date's target week, indexed by issuance date
        week_terciles = terciles.sel(time=batch + pd.Timedelta(days=(w - 1) * 7))
        week_terciles = week_terciles.assign_coords(time=batch).rename(time="init_time")
        dry_mask = week_terciles.isel(quantile=-1, drop=True) < DRY_THRESHOLD
        complete = week_members.notnull().all("ensemble_member")
        for k, label in enumerate(labels):
            tercile = week_terciles.isel(quantile=k, drop=True)
            tercile = tercile.where(~(tercile < DRY_THRESHOLD), 0)
            fk = (week_members < tercile).mean("ensemble_member").astype("float32")
            fk = fk.where(complete & tercile.notnull() & ~dry_mask)
            out[label].append(fk)
    for label in labels:
        fk = xr.concat(out[label], dim=xr.DataArray(lead_coord, dims="lead", name="lead"))
        fk = fk.rename(init_time="issuance_date").transpose(
            "issuance_date", "lead", "latitude", "longitude")
        ds = fk.drop_vars([c for c in fk.coords if c not in fk.dims]).to_dataset(name=label)
        ds.attrs.update(
            description=f"Fraction of Cumulus members below IMERG tercile {label[1]} of the target week",
            source=args.input,
            lead_convention="target week starts on issuance_date + lead - 1 day; "
                            "lead 15 = week 3 (days 15-21), lead 22 = week 4 (days 22-28)",
            dry_threshold=f"{DRY_THRESHOLD} mm per week, as imerg-cdf.py",
        )
        for var in ds.variables.values():
            var.encoding = {}
        ds = ds.chunk({"issuance_date": 1, "lead": -1, "latitude": -1, "longitude": -1})
        if mode == "w":
            save_data(ds, f"cumulus-{label}", mode="w")
        else:
            save_data(ds, f"cumulus-{label}", mode="a", append_dim="issuance_date")
    mode = "a"
    toc()
