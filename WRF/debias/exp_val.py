"""
Author: Sydney Smith
Date Created: 12-1-2026
"""

import glob
import numpy as np
import pandas as pd
from pathlib import Path
from statsmodels.distributions.empirical_distribution import ECDF
import sys
import xarray as xr

# ==================================
# - Establish Relative File Path - 
# ==================================

current_dir = Path(__file__).resolve().parent
parent_dir = current_dir.parent

# Import custom python modules from other directories
sys.path.append(str(current_dir))
from qdm_man import running_window_slice, loc_sel

sys.path.append(str(current_dir / 'plots'))
from validation import cdf_masked


# Set date of interest to June 15
dates = ['1988-01-15', '1988-04-15', '1988-07-15', '1988-10-15']

# SLC airport coordinates
lat = 40.788
lon = -111.978

# List of plot labels and variables
labels = ['a.', 'b.', 'c.', 'd.']
var = 'pr'

for i, date in enumerate(dates):

    # Format date as datetime object
    date = pd.to_datetime(date)
    print(date)

    # Open datasets for given variable
    obs_path = glob.glob(str(current_dir / 'gridMET' / f'*{var}*.nc'))
    obs = xr.open_dataset(obs_path[0], decode_times = True)

    mod_path = glob.glob(str(current_dir / 'daily' / f'*{var}*.nc'))
    mod = xr.open_dataset(mod_path[0], decode_times = True)

    debiased_hist_path = glob.glob(str(current_dir / 'wrfout' / f'*{var}*1985-2014_left.nc'))
    db_hist = xr.open_dataset(debiased_hist_path[0], decode_times = True)

    debiased_fut_path = glob.glob(str(current_dir / 'wrfout' / f'*{var}*2015-2099_left.nc'))
    db_fut = xr.open_dataset(debiased_fut_path[0], decode_times = True)

    # Slice dataset to a specific location
    obs_sel = loc_sel(obs, var, lat, lon)
    mod_sel = loc_sel(mod, var, lat, lon)
    db_hist_sel = loc_sel(db_hist, var, lat, lon)
    db_fut_sel = loc_sel(db_fut, var, lat, lon)

    # Slice dataset down to a given window size centered on date
    # Default window size is 31 days
    window_size = 31
    obs_window = running_window_slice(obs_sel, date, window_size)
    mod_window = running_window_slice(mod_sel, date, window_size)
    db_hist_window = running_window_slice(db_hist_sel, date, window_size)
    db_fut_window = running_window_slice(db_fut_sel.copy(deep = True), date, window_size)

    # Slice into historical and future periods
    hist_window = mod_window.sel(time = mod_window.time.dt.year.isin(range(1985, 2015)))
    fut_window = mod_window.sel(time = mod_window.time.dt.year.isin(range(2015, 2099)))

    # Calculate a CDF for each array
    obs_cdf = ECDF(obs_window)
    hist_cdf = ECDF(hist_window)
    fut_cdf = ECDF(fut_window)
    db_hist_cdf = ECDF(db_hist_window)
    db_fut_cdf = ECDF(db_fut_window)

    # Mask CDF outputs
    obs_x, obs_y = cdf_masked(obs_cdf)
    raw_hist_x, raw_hist_y = cdf_masked(hist_cdf)
    raw_fut_x, raw_fut_y = cdf_masked(fut_cdf)
    debiased_hist_x, debiased_hist_y = cdf_masked(db_hist_cdf)
    debiased_fut_x, debiased_fut_y = cdf_masked(db_fut_cdf)

    print(f'obs: {float(np.trapezoid(1 - obs_y, obs_x))}')
    print(f'raw_hist: {float(np.trapezoid(1 - raw_hist_y, raw_hist_x))}')
    print(f'raw_fut: {float(np.trapezoid(1 - raw_fut_y, raw_fut_x))}')
    print(f'debiased_hist: {float(np.trapezoid(1 - debiased_hist_y, debiased_hist_x))}')
    print(f'debiased_fut: {float(np.trapezoid(1 - debiased_fut_y, debiased_fut_x))}')

