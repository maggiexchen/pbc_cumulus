# Model attributes
import json
import os
from importlib.resources import files

MODEL_NAME="cumuluspp"
SELECTED_SUBMODEL_PARAMS_FILE = files(f"models.{MODEL_NAME}").joinpath("selected_submodel.json")

def get_selected_submodel_name(gt_id, target_horizon):
    """Returns the name of the selected submodel for this model and given task

    Args:
      gt_id: ground truth identifier 
      target_horizon: string in {"15", "22"}
    """
    # Read in selected model parameters for given task
    with open(SELECTED_SUBMODEL_PARAMS_FILE, 'r') as params_file:
        json_args = json.load(params_file)[f'{gt_id}_{target_horizon}']
    # Return submodel name associated with these parameters
    return get_submodel_name(**json_args)

def get_submodel_name(fit_intercept=True, years=20, margin_in_days=None, 
                      days=1, loss="mse", first_lead=15, last_lead=15):
    """
    Returns submodel name for a given setting of model parameters; leads 15 and 22
    (the first days of weeks 3 and 4) appear as week3 and week4
    """
    first_week, last_week = (int(first_lead) - 1) // 7 + 1, (int(last_lead) - 1) // 7 + 1
    week = f"week{first_week}" if first_week == last_week else f"week{first_week}-{last_week}"
    submodel_name = f"{MODEL_NAME}-debias{fit_intercept}_years{years}_margin{margin_in_days}_days{days}_{week}_loss{loss}"
    return submodel_name