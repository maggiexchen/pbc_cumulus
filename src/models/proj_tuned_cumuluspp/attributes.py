# Model attributes
from importlib import import_module
BASE_MODEL_NAME = "tuned_cumuluspp"

def get_selected_submodel_name(gt_id, target_horizon):
    """Returns the name of the selected submodel for this model and given task

    Args:
      gt_id: string measurement variable, "f1_pr" or "f2_pr"
      target_horizon: string in {"15", "22"}
    """
    # Derive submodel name from base model's selected submodel name
    attr = import_module(f"models.{BASE_MODEL_NAME}.attributes")
    return f"proj_{attr.get_selected_submodel_name(gt_id, target_horizon)}"
