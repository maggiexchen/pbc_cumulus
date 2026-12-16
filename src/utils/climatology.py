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
