DEFAULT_INPUT_PATH = "/mnt/postprocessing/imerg-fr/0p25/weekly/total_precipitation_7d_acc.zarr"
VAR_NAME = "total_precipitation_7d_acc"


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
