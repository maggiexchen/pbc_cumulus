# PBC-Cumulus

This repository applies PBC to Cumulus weekly hindcasts. It produces tercile probabilities for weeks 3 and 4 (days 15–21 and 22–28) over the experiment-card Africa box.

It is a fork of PBC. Forecast systems not used for Cumulus (ECMWF, FuXi, MSN, AIWQ, the operational de-biased baselines) have been removed.

## Where data and outputs live

PBC reads `data/` and writes `models/`, both relative to the repository root. In this repository those two names are links to shared post-processing folders:

| Link in repo | Points to | Holds |
|---|---|---|
| `data` | `/mnt/postprocessing/pbc/data` | PBC-ready inputs (`<name>.zarr`) |
| `models` | `/mnt/postprocessing/pbc/models` | Forecasts written by each model |

Create the links once, inside the Docker session:

```
ln -s /mnt/postprocessing/pbc/data data
ln -s /mnt/postprocessing/pbc/models models
```

`.gitignore` lists `/data` and `/models`, so the links are never committed. Each file has one writer: do not write by hand into a folder that a script owns.

## IMERG truth and terciles

The shared reference files, made by `src/data/datasets/imerg-terciles.py` and used by every post-processing method:

- `/mnt/postprocessing/imerg-fr/0p25/weekly/...` holds weekly totals in mm.
- `/mnt/postprocessing/imerg-fr/0p25/weekly/terciles/imerg-terciles-1998-2020.zarr` holds thresholds from a fixed 1998–2020 climatology, one per calendar day.
- **Both are labelled by the end of the week:** `valid_time` is the midnight after the 7-day window.

The PBC-ready copies are made by `src/data/datasets/imerg_pbc_ready.py`:

| File | Variable and dimensions | Time label |
|---|---|---|
| `data/imerg-pr.zarr` | `pr(time, latitude, longitude)`, mm | First day of the week (`valid_time − 7 days`), as for PBC's ERA5 files |
| `data/imerg-terciles.zarr` | `pr(time, quantile, latitude, longitude)`, quantiles 1/3 and 2/3 | Daily week starts from 2001-01-01 to 2025-01-31; each start gets the threshold of its week's end |

Conventions shared by both copies:

- Latitude increases from south to north.
- Longitude runs 0–360 and is sorted. The Africa box (26°W to 60°E) is therefore stored as 0–60 followed by 334–359.75. To select part of it, use `subset_region` in `src/models/utils/eval_util.py`, not `slice(-26, 60)`.
- Values are float32.

To regenerate the copies:

```
python src/data/datasets/imerg_pbc_ready.py --lat-min -47 --lat-max 40 --lon-min -26 --lon-max 60 --overwrite
```

The shared files stay unchanged. The two steps may be merged later.

## Model chain

Wherever upstream PBC says `aifs`, this repository has a `cumulus` equivalent. The models run in this order:

```
Persistence track:  perpp_cumulus ──► proj_perpp_cumulus ───────────────┐
                                                                        ├─► pbc_cumulus (average)
Bias track:         cumuluspp ──► tuned_cumuluspp ──► proj_tuned_cumuluspp ┘
```

| Model | What it does |
|---|---|
| `perpp_cumulus` | Persistence++ applied to raw Cumulus |
| `cumuluspp` | Debias++ applied to raw Cumulus |
| `tuned_cumuluspp` | `cumuluspp` with its settings tuned on the most recent years before the test period. The tuning years must not overlap any held-out evaluation years. |
| `proj_*` | Projects a corrected forecast onto calibrated tercile probabilities |
| `pbc_cumulus` | The average of `proj_perpp_cumulus` and `proj_tuned_cumuluspp` |

`tuner` and `projector` are generic steps. Their defaults still name ECMWF models, so pass the Cumulus model names explicitly.

Horizons are `15` (week 3, days 15–21) and `22` (week 4, days 22–28); targets are `imerg-f1_pr` and `imerg-f2_pr`. Run order, per target and horizon:

```
python src/data/datasets/cumulus-cdf.py                       # once: data/cumulus-f{1,2}_pr.zarr
python src/models/cumuluspp/bulk_batch_predict.py imerg-f1_pr 15 -t std_tune
python src/models/cumuluspp/bulk_batch_predict.py imerg-f1_pr 15 -t std_tune -mo
python src/models/tuner/batch_predict.py imerg-f1_pr 15 -mn cumuluspp -y 3 -t std_cumulus_test
python src/models/perpp_cumulus/batch_predict.py imerg-f1_pr 15 -t std_cumulus_test
python src/models/projector/batch_predict.py imerg-pr 15 -mn tuned_cumuluspp -sn tuned_cumuluspp_on_years3_marginNone -q 2 -t std_cumulus_test
python src/models/projector/batch_predict.py imerg-pr 15 -mn perpp_cumulus -sn perpp_cumulus-yearsall_marginNone_clim20 -q 2 -t std_cumulus_test
python src/models/pbc_cumulus/bulk_batch_predict.py imerg-f1_pr 15 -t std_cumulus_test
```

The projector handles f1 and f2 together, so run it after both targets.

IMERG is treated as arriving 1 day late (`get_measurement_lag`): IMERG Late is released about half a day after the fact, so models only see a week's IMERG 8 days after it starts, as in real time.

## Years

- Test years: 2021–2024.
- Thresholds: fixed 1998–2020 climatology.

## How we work

- New files are pushed to `main` with a clear commit message.
- Changes to existing files go through a pull request, so the changes are easy to follow.
- Never commit `config.env` or share its keys.
