# %%
"""
Saves raw (not post-processed) Cumulus tercile probabilities in the model layout, so that
the evaluation scripts can score raw Cumulus exactly like pbc_cumulus (same dates, same mask).

Reads data/cumulus-fk_pr.zarr (fraction of Cumulus members below IMERG tercile k, indexed by
issuance date), selects the lead for the horizon, shifts issuance dates to target dates
(issuance + lead - 1) and writes one file per target date to
  models/cumulus/submodel_forecasts/cumulus/<task>/<task>-YYYYMMDD.nc
No projection is needed: a member fraction below the lower tercile can never exceed the
fraction below the upper tercile, so f1 <= f2 already holds. Adapted from models/aifs.

Example usages:
  python src/models/cumulus/batch_predict.py imerg-f1_pr 15 -t std_cumulus_test
  for f in f1 f2; do for horizon in 15 22; do
    python src/models/cumulus/batch_predict.py imerg-${f}_pr $horizon -t std_cumulus_test
  done; done

Positional args:
  gt_id: imerg-f1_pr or imerg-f2_pr
  horizon: 15 or 22

Named args:
  --target_dates (-t): target dates for batch prediction (default: std_cumulus_test)
"""

# %%
import os
from argparse import ArgumentParser
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd
from models.utils.data_utils import get_measurement_variable, use_lsmask
from models.utils.general_util import printf, tic, toc
from models.utils.experiments_util import get_forecast_delta
from models.utils.eval_util import get_target_dates
from utils.data_io import load_data, save_to_netcdf

parser = ArgumentParser()
parser.add_argument("pos_vars", nargs="*")  # gt_id and horizon
parser.add_argument('--target_dates', '-t', default="std_cumulus_test")
args, opt = parser.parse_known_args()
gt_id = args.pos_vars[0]
horizon = args.pos_vars[1]
target_dates = args.target_dates

measurement_variable = get_measurement_variable(gt_id)  # e.g. f1_pr
task = f"{gt_id}_{horizon}"
target_date_objs = get_target_dates(target_dates, horizon=horizon)
cumulus_delta = get_forecast_delta(horizon)  # lead - 1, e.g. 14 for horizon 15
model_name = "cumulus"
submodel_name = "cumulus"

# %%
printf(f"Loading Cumulus probabilities cumulus-{measurement_variable}, lead {horizon}")
tic()
ds = load_data(f"cumulus-{measurement_variable}", lsmask=use_lsmask(gt_id))
ds = ds.sel(lead=np.timedelta64(int(horizon), 'D'), drop=True).load()
toc()

ds = ds.rename({'issuance_date': 'time'})
printf(f"Shifting issuance dates by {cumulus_delta} days to target dates")
ds = ds.assign_coords(time=ds.time + pd.Timedelta(days=cumulus_delta))
ds = ds.dropna(dim='time', how='all')

forecast_targets = ds.get_index('time').intersection(target_date_objs)
printf(f"{len(forecast_targets)} of {len(target_date_objs)} target dates have a Cumulus forecast")

# %%
preds_dir = os.path.join('models', model_name, 'submodel_forecasts', submodel_name, task)
for target_date_obj in sorted(forecast_targets):
    target_date_str = datetime.strftime(target_date_obj, '%Y%m%d')
    preds_f = Path(os.path.join(preds_dir, f'{task}-{target_date_str}.nc'))
    if os.path.isfile(preds_f):
        printf(f"prior forecast exists for target {target_date_str}")
        continue
    # Select with a list to keep the time dimension, as the other models do
    pred = ds.sel(time=[target_date_obj])
    printf(f"Saving to {preds_f}")
    save_to_netcdf(pred, preds_f)
