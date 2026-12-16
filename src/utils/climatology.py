import numpy as np
import pandas as pd

CLIM_YEAR = 2000  # Leap year used to date a climatology's calendar days


def to_clim_time(dates):
    '''Map a date or dates to a climatology's time coordinate (same month and day in
    CLIM_YEAR): a Timestamp for one date, else a DatetimeIndex, for .sel(time=...).'''
    if pd.api.types.is_scalar(dates):
        date = pd.Timestamp(dates)
        return pd.Timestamp(CLIM_YEAR, date.month, date.day)
    dates = pd.DatetimeIndex(pd.to_datetime(dates))
    return pd.DatetimeIndex(pd.to_datetime({"year": CLIM_YEAR, "month": dates.month, "day": dates.day}))


def nan_quantile(values, quantiles, axis=0):
    '''Fast np.nanquantile (linear method) along axis; all-NaN slices give NaN.

    Return: float32 array, quantiles first, then the other axes of values.'''
    values = np.moveaxis(np.asarray(values), axis, 0)
    out = np.full((len(quantiles),) + values.shape[1:], np.nan, dtype="float32")
    if values.shape[0] == 0:
        return out
    ordered = np.sort(values, axis=0)
    n = np.count_nonzero(~np.isnan(values), axis=0)
    valid = n > 0
    for i, q in enumerate(quantiles):
        h = (np.maximum(n, 1) - 1) * q
        lo = np.floor(h).astype(np.intp)
        hi = np.minimum(lo + 1, np.maximum(n, 1) - 1)
        below = np.take_along_axis(ordered, lo[None], axis=0)[0].astype("float64")
        above = np.take_along_axis(ordered, hi[None], axis=0)[0].astype("float64")
        out[i] = np.where(valid, below + (h - lo) * (above - below), np.nan)
    return out
