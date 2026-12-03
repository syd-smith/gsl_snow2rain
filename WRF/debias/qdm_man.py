#%%
"""
Author: Sydney Smith
Date Created: September 29, 2026
"""

from datetime import datetime
import glob
from loguru import logger
import numpy as np
import os
import pandas as pd
from pathlib import Path
import sys
import time
import xarray as xr
from xclim.core.calendar import get_calendar

# ==================================
# - Establish Relative File Path - 
# ==================================

current_dir = Path(__file__).resolve().parent
sys.path.append(str(current_dir.parent.parent))
from from_savanna.solar_radiation_bounds import calculate_daily_solar_radiation

# ===================
# - Set Up Logger - 
# ==================

# Create directory for log files if it doesn't already exist
log_path = str(current_dir / 'log')
os.makedirs(log_path, exist_ok = True)

# String filename
log_filename = datetime.now().strftime('log/%Y-%m-%d_%H-%M-%S_qdm.log')

# Custom format for log prints
log_format = log_format = '<cyan>{time:HH:mm:ss}</cyan> | <level>{level:>8}</level> | <yellow>{name}</yellow>:<cyan>{function}</cyan>:line <magenta>{line}</magenta> - <level>{message}</level>'

# Removes the default stderr sink
logger.remove()  
# Anything above info to console
logger.add(sys.stderr, colorize = True, format = log_format, level = 'INFO') 
# Anything above debug to log file
logger.add(log_filename, colorize = False, format = log_format, level = 'DEBUG')
logger.debug(f'Log files saved to {log_path}')

# ==================
# ---- Classes ----
# ==================

class StepFunc3D:
    def __init__(self, x, y, ival = 0, sorted = False, side = 'left'):
        # Check that the side parameter is valid
        if side.lower() not in ['right', 'left']:
            raise ValueError('Side can take the values "right" or "left."')
        self.side = side

        # Convert input arrays to numpy arrays and store them as instance variables
        self.x = np.asarray(x, dtype = float)
        self.y = np.asarray(y, dtype = float)
        self.ival = ival

        # Ensure that x and y have the same shape and at least one dimension
        if self.x.shape != self.y.shape:
            raise ValueError('x and y must have the same shape.')
        if self.x.ndim < 1:
            raise ValueError('x and y must have at least 1 dimension.')

        # Sort x and y along time dimension (axis = 0) if not already sorted
        if not sorted: 
            self.x = np.sort(self.x, axis = 0)
            self.y = np.sort(self.y, axis = 0)

        # Store the number of steps in the step function based on the size of the time dimension
        self.n_steps = self.x.shape[0]

    def __call__(self, lookup):
        """
        Make the step function a callable object that acts like a function.
        """
        lookup = np.asarray(lookup, dtype = float)

        # Adds a leading time dimension if the array passed is missing one (i.e. if it is only lat and lon)
        if lookup.ndim == self.x.ndim - 1:             
            lookup = lookup[None]

        # Ensures that the second and third dimensions (spatial dimensions) match the input array's
        if lookup.shape[1:] != self.x.shape[1:]:
            raise ValueError(f'Spatial dims must be {self.x.shape[1:]}, got {lookup.shape[1:]}.')

        # np.less() checks whether x1 is less than x2 (boolean)
        # np.less_equal() same as above but checks if less than or equal to
        below = np.less if self.side == 'left' else np.less_equal # Choses where the step should take place

        # Starts the step counter from the highest possible step
        n = self.n_steps

        # Create an array filled with zeros as placeholders in the shape of lookup  
        # This array is used as a counter to track what step in the step function that individual data point should stop at  
        count = np.zeros(lookup.shape, dtype = np.intp)

        # Use smart searching to eliminate how many times you have to look through data to find an adequate step
        # Loop through an array of indicies to determine the step at which each data point should stop
        for step in 2 ** np.arange(int(np.log2(n)), -1, -1):
            # Generates the number to test against
            probe = count + step

            # Bound index to prevent it from going outside possible time indicies
            bounded_idx = np.minimum(probe, n) - 1

            # Pull x values that correspond to given indice
            x_probe = np.take_along_axis(self.x, bounded_idx, axis = 0)

            # Update the count based on whether the probe step is valid and the x_probe is below the lookup value
            count = np.where((probe <= n) & below(x_probe, lookup), probe, count)

        # Adjust steps for indexing
        tind = count - 1
        # Smooth any negative values to 0 therefore pulling the smallest possible y value                                
        smoother = np.maximum(tind, 0) # Return the highest of the two values

        # Take the y values corresponding to the smoothed indices
        result = np.take_along_axis(self.y, smoother, axis = 0)
        # Replace every tind < 0 with the initial value (ival)
        result = np.where(tind < 0, self.ival, result)

        return result

class vectorized_QDM(StepFunc3D):
    """
    This class expects a 3D array of (time, lat, lon). CDF calculations are performed along the time axis
    therefore returning a unique CDF for each grid point.

    X output: sorted data values
    Y output: cumulative probabilities ranging from 1/N to 1
    """

    def __init__(self, data, axis = 0, side = 'left'):
        # Convert input data into np.array
        arr = np.asarray(data, dtype = float)

        # Check that the axis the caclulation is performed along is axis 0 or the time axis
        if axis != 0:
            # Set selected axis to the first axis
            arr = np.moveaxis(arr, source = axis, destination = 0)

        # Get the number of observations along the time axis
        nobs = arr.shape[0]
        # Sort the data along the time axis
        sorted_x = np.sort(arr, axis = 0)

        # Generate a 1D array of percentiles based on the number of observations in the time axis
        percentile_1d = np.arange(1, nobs + 1, dtype = float) / nobs
   
        # Broadcast the percentile values to each location 
        sorted_y = np.broadcast_to(percentile_1d[:, None, None], sorted_x.shape).copy() # Add None for the lat and lon dims so it knows to stretch over those
        # .copy() makes it it's own array that is stored in memory (not dependent on percentile_1d)

        # Initialize the StepFunc3D parent class -> makes the empirical CDF callable as a step function
        super().__init__(x = sorted_x, y = sorted_y, ival = 0, sorted = True, side = side)

# TODO: linear interpolation for the inverse QDM
    def inverse(self, p):
        """
        Inverts the QDM function to accept percentiles and return data values.
        """
        p = np.asarray(p, dtype = float)

        # Adds a leading time dimension if the array passed is missing one (i.e. if it is only lat and lon)    
        if p.ndim == self.x.ndim - 1:
            p = p[None]

        # Ensures that the second and third dimensions (spatial dimensions) match the input array's
        if p.shape[1:] != self.x.shape[1:]:
            raise ValueError(f'Spatial dims must be {self.x.shape[1:]}, got {p.shape[1:]}.')

        # Checks that all percentile values are between 0 and 1
        if np.any((p < 0) | (p > 1)):                      
            raise ValueError('Percentiles must be between 0 and 1.')

        n = self.n_steps

        # k is the rank of the reference value you want by essentially reversing the percentile calculation from above
        k = np.clip(np.ceil(p * n - 1e-9), 1, n)

        # Convert rank to valid index
        idx = k.astype(np.intp) - 1

        # Use the index to gather the corresponding values from the sorted array
        result = np.take_along_axis(self.x, idx, axis = 0)
        return result
    
# =====================
# ---- Functions ----
# =====================

def loc_sel(ds, var, lat, lon):
    """
    Select the nearest point to the lat and lon dims passed.
    """
    logger.info(f'Selecting nearest location to {lat}, {lon}.')

    # Select single array along time dim to reduce ds size
    lat_2d = ds['lat'].isel(time = 0)
    lon_2d = ds['lon'].isel(time = 0)

    # Find the vector distance from the coordinates passed to every coordinate pair on the dataset's grid
    dist = (lat_2d - (lat)) ** 2 + (lon_2d - (lon)) ** 2

    # Find the min distance and pull out its x and y index values
    dist_min = dist.argmin()
    logger.info(f'Point selected is {dist_min} from {lat}, {lon}.')
    y_idx, x_idx = np.unravel_index(dist_min, dist.shape)
    logger.info(f'Min distance is located at {x_idx}, {y_idx}.')
    
    # Pull grid's spatial dims dynamically
    spatial_dims = ds[var].dims

    # Select min distance grid point using isel
    point_data = ds[var].isel({
        spatial_dims[1]: y_idx,
        spatial_dims[2]: x_idx
    }).squeeze()

    # Pull the exact lat and lon values from the original dataset 
    selected_lat = float(ds['lat'].isel(time = 0, south_north = int(y_idx), west_east = int(x_idx)).values)
    selected_lon = float(ds['lon'].isel(time = 0, south_north = int(y_idx), west_east = int(x_idx)).values)

    logger.info(f'New lat: {selected_lat}')
    logger.info(f'New lon: {selected_lon}')

    return point_data

def running_window_slice(data, date, day_window = 31):
    """"
    Select only data within the window length (measured in number of days and centered around
    date given) across the entire dataset.
    """
    # Ensure date is a string in the proper format
    date_pd = pd.to_datetime(date)
    target_doy = date_pd.dayofyear

    # Ensure the running window length is an odd number (has to be odd for the given day to sit in the exact middle of the window)
    if day_window % 2 == 0:
        logger.error('Window length must be an odd numer.')
        return

    # Cut running window in half to center it around selected date
    half_window = (day_window - 1) / 2
    logger.info(f'Half day window size: {half_window}')

    # Calculate start and end DOY
    start_doy = target_doy - half_window
    stop_doy = target_doy + half_window

    # Dictionary pulled from xclim.core.calendar source code
    max_doy = {
        "standard": 366,
        "gregorian": 366,
        "proleptic_gregorian": 366,
        "julian": 366,
        "noleap": 365,
        "365_day": 365,
        "all_leap": 366,
        "366_day": 366,
        "360_day": 360,
    }
    # TODO: address flexible number of max days in a dataset -> not every year is the same length

    # Find data's calendar type and use to set max number of days in a year
    cal_type = get_calendar(data)
    max_days = max_doy[cal_type]

    # DOY calendar counter starts at 1 so if below this then slicing needs to dip into december of the previous year
    if start_doy < 1:
        # Uses max days for wrapping (set to loop on leap year)
        alt_start = start_doy + max_days
        window = data.sel(time = (data.time.dt.dayofyear >= alt_start) | (data.time.dt.dayofyear <= stop_doy))

    elif stop_doy > max_days:
        # Wraps around into January of the following year if it is over the max amount of days
        alt_stop = stop_doy - max_days
        window = data.sel(time = (data.time.dt.dayofyear >= start_doy) | (data.time.dt.dayofyear <= alt_stop))

    else:
        # Normal window within the year
        window = data.sel(time = (data.time.dt.dayofyear >= start_doy) & (data.time.dt.dayofyear <= stop_doy))

    logger.info(window)
    logger.info(f'Data sliced to {day_window} day running window for {date}.')

    return window

def doy_mask(ds, date):
    """
    Mask a dataset to include only data for a given day of year. Date must be a valid date that 
    exists within the dataset formatted as '%Y-%m-%d'.
    """
    # Ensure date is pandas datetime object
    date = pd.to_datetime(date)
    logger.info(f'Masking dataset for {date}.')

    # Select day of interest and create mask
    day = int(date.strftime('%d'))
    month = int(date.strftime('%m'))
    mask = (ds.time.dt.month == month) & (ds.time.dt.day == day)

    if not mask.any():
        logger.warning(f'No date found for {date}.')

    # Apply mask to dataset
    masked = ds.where(mask, drop = True)
    logger.info(masked)

    return masked

def vect_app_hist(obs, hist, var, date, day_window):
    """
    Debias model data for a given date as a vectorized process. 3D array should be organized as
    (time, lat, lon) where debiasing is performed along the time axis. All data inputs should 
    first be detrended before being passed to this function. For debiasing the historical period 
    (that corresponds with obs) only.
    """
    # Slice data into 31 day running windows centered on given date (note: 31 days is defualt setting)
    obs_sliced = running_window_slice(obs, date, day_window)
    logger.info(f'NaNs in obs running window: {float(obs_sliced[var].isnull().sum().values)}')

    hist_sliced = running_window_slice(hist, date, day_window)
    logger.info(f'NaNs in hist running window: {float(hist_sliced[var].isnull().sum().values)}')

    # End function if NaNs are present in the source data
    if obs_sliced[var].isnull().any() or hist_sliced[var].isnull().any():
        logger.error('NaNs detected in source data.')
        return NotImplementedError

    # Create CDFs from sliced datasets
    obs_cdf = vectorized_QDM(obs_sliced[var].values)
    hist_cdf = vectorized_QDM(hist_sliced[var].values)

    # Mask dataset to given date
    hist_date = doy_mask(hist, date) # This should select day of interest across all years in ds
    logger.info(f'Dataset sliced down to date of interest: {date}')
    logger.info(hist_date)

    # Use hist_cdf like a function to find all of the percentiles in fut_date
    hist_percentiles = hist_cdf(hist_date[var].values)
    logger.info(f'Percentile values for model data: {hist_percentiles}')
    logger.info(f'NaNs in hist_percentiles: {float(np.isnan(hist_percentiles).sum())}')

    # Perform bias adjustment
    # Find data points for every percentile in mod_percentiles
    mod_bias_corrected = obs_cdf.inverse(hist_percentiles)

    # End script early if there are Nans in data
    if np.isnan(mod_bias_corrected).any():
        logger.error(f'NaNs in debiased data: {float(np.isnan(mod_bias_corrected).sum())}')
        logger.info(f'Nan error occured on {date}.')
        return None

    logger.info('Mod data successfully bias corrected!')
    logger.info(mod_bias_corrected)
    logger.info(f'Bias corrected max: {mod_bias_corrected.max()}')
    logger.info(f'Bias corrected min: {mod_bias_corrected.min()}')

    return mod_bias_corrected

def dry_day_adjustment(hist, fut, dd_thresh):
    """
    Handle edge cases for multipicative bias variables under the dry day threshold. Wet is defined as
    being above the dry day threshold and dry is defined as being below the threshold.
    """

    # Handling if both historical and future are dry -> set offset ratio to 1 (no change)
    dry_cond = (hist <= dd_thresh) & (fut <= dd_thresh)
    fut_offset = np.where(dry_cond, 1.0, np.nan) 

    # Handling if histroical is dry and future is wet -> use dd_thresh in denomenator to avoid divide by zero errors
    dry_wet_cond = (hist <= dd_thresh) & (fut > dd_thresh)
    fut_offset = np.where(dry_wet_cond, fut/dd_thresh, fut_offset)

    # Handling if both historical and future are wet -> expected case (fut/hist)
    wet_cond = (hist > dd_thresh) & (fut > dd_thresh)
    fut_offset = np.where(wet_cond, fut/hist, fut_offset)

    # Handling if historical is wet and future is dry -> use dd_thresh in numerator to avoid setting precip to zero
    wet_dry_cond = (hist > dd_thresh) & (fut <= dd_thresh)
    fut_offset = np.where(wet_dry_cond, dd_thresh/hist, fut_offset)

    # Ensure an offset value was applied to every data point
    if np.isnan(fut_offset).any():
        logger.error(f'NaNs in fut_offset: {float(np.isnan(fut_offset).sum())}')
        return None

    # Bound offset ratios to be no greater than 5.0
    # Where fut_offset is less than or equal to 5 leave fut value else replace value with 5
    fut_offset_bounded = np.where(fut_offset <= 5, fut_offset, 5.0)

    # Log change in data
    logger.info('fut_offset before dry day adjustment was applied:')
    logger.info(fut)
    logger.info('fut_offset after dry day adjustment was applied:')
    logger.info(fut_offset_bounded)

    return fut_offset_bounded

def vect_app_fut(obs, hist, mod, var, date, day_window, bias_type, dry_day_threshold):
    """
    Debias model data for a given date as a vectorized process. 3D array should be organized as
    (time, lat, lon) where debiasing is performed along the time axis. All data inputs should 
    first be detrended before being passed to this function. Assumes all model inputs are 
    independent of the historical period.
    """
    # Separate out future data
    # fut = mod.sel(time = slice('2015-01-01', '2099-12-31'))

    # Slice data into 31 day running windows centered on given date (note: 31 days is defualt setting)
    obs_sliced = running_window_slice(obs, date, day_window)
    logger.info(f'NaNs in obs running window: {float(obs_sliced[var].isnull().sum().values)}')

    hist_sliced = running_window_slice(hist, date, day_window)
    logger.info(f'NaNs in hist running window: {float(hist_sliced[var].isnull().sum().values)}')

    mod_sliced = running_window_slice(mod, date, day_window)
    logger.info(f'NaNs in mod running window: {float(mod_sliced[var].isnull().sum().values)}')
    logger.info('Datasets sliced into running windows.')

    # Use to check that means from the window slices are different for each date used
    logger.info(f"Date: {date.strftime('%Y-%m-%d')} | Obs Mean: {obs_sliced[var].mean().values}")
    logger.info(f"Date: {date.strftime('%Y-%m-%d')} | Hist Mean: {hist_sliced[var].mean().values}")
    logger.info(f"Date: {date.strftime('%Y-%m-%d')} | Mod Mean: {mod_sliced[var].mean().values}")
    
    # End function if NaNs are present in the source data
    if obs_sliced[var].isnull().any() or hist_sliced[var].isnull().any() or mod_sliced[var].isnull().any():
        logger.error('NaNs detected in source data.')
        return NotImplementedError

    # Create CDFs from sliced datasets
    obs_cdf = vectorized_QDM(obs_sliced[var].values)
    hist_cdf = vectorized_QDM(hist_sliced[var].values)
    mod_cdf = vectorized_QDM(mod_sliced[var].values)
    
    # Mask original dataset to given date
    mod_date = doy_mask(mod, date) # This should select day of interest across all years in ds
    logger.info(f'Dataset sliced down to date of interest: {date}')
    logger.info(mod_date)

    # Use mod_cdf like a function to find all of the percentiles in for data points in fut_date
    mod_percentiles = mod_cdf(mod_date[var].values)
    logger.info(f'Percentile values for mod data: {mod_percentiles}')
    logger.info(f'NaNs in mod_percentiles: {float(np.isnan(mod_percentiles).sum())}')

    # Find observational data points for every percentile in mod_percentiles
    obs_vals = obs_cdf.inverse(mod_percentiles)
    logger.info(f'NaNs in obs_vals: {float(np.isnan(obs_vals).sum())}')
    logger.info(f'Obs values for given percentiles: {obs_vals}')

    # Find observational data points for every percentile in mod_percentiles
    hist_vals = hist_cdf.inverse(mod_percentiles)
    logger.info(f'NaNs in hist_vals: {float(np.isnan(hist_vals).sum())}')
    logger.info(f'Historical values for given percentiles: {hist_vals}')

    if bias_type == 'additive':
        # Calculate the future offset (difference between historical and future period)
        fut_offset = mod_date[var].values - hist_vals

        # Apply future offset to observational values 
        mod_bias_corrected = obs_vals + fut_offset

    elif bias_type == 'multiplicative': # Should only be used for precipitation and specific humidity
        # Calculate the future offset (ratio between historical and future period)
        fut_offset = dry_day_adjustment(hist_vals, mod_date[var].values, dry_day_threshold)

        # Apply future offset to observational values 
        mod_bias_corrected = obs_vals * fut_offset

    else:
        logger.error('Incorrect bias_type selected. Please use "additive" or "multiplicative".')
        return None

    # End script early if there are Nans in data
    if np.isnan(mod_bias_corrected).any():
        logger.error(f'NaNs in debiased data: {float(np.isnan(mod_bias_corrected).sum())}')
        logger.info(f'Nan error occured on {date}.')
        return None

    logger.info('Mod data successfully bias corrected!')
    logger.info(mod_bias_corrected)
    logger.info(f'Bias corrected max: {mod_bias_corrected.max()}')
    logger.info(f'Bias corrected min: {mod_bias_corrected.min()}')

    ### Save fut_offset and bias data ###
    bias_dir = current_dir / 'wrfout' / 'bias' / var
    os.makedirs(bias_dir, exist_ok = True) # Don't make if it already exists
    offset_dir = current_dir / 'wrfout' / 'fut_offset' / var
    os.makedirs(offset_dir, exist_ok = True)

    # Generate save name for saving data
    bias_path = os.path.join(bias_dir, f'{var}_{date.strftime("%Y-%m-%d")}.nc')
    offset_path = os.path.join(offset_dir, f'{var}_{date.strftime("%Y-%m-%d")}.nc')

    # Calculate bias
    if bias_type == 'additive':
        bias = hist_vals - obs_vals

    elif bias_type == 'multiplicative':
        bias = dry_day_adjustment(obs_vals, hist_vals, dry_day_threshold)

    # Make copy of mod_loc to plug debiased data into
    template = mod_date.copy(deep = True)

    # Pull out date information
    day = int(date.strftime('%d'))
    month = int(date.strftime('%m'))

    # Plug data into template dataset
    mask = (template.time.dt.month == month) & (template.time.dt.day == day)
    template[var].data[mask] = bias 
    template.to_netcdf(bias_path)

    # Save offset data
    template[var].data[mask] = fut_offset 
    template.to_netcdf(offset_path)

    return mod_bias_corrected

def QDM(obs, hist, mod, var, period = 'future', **kwargs):
    """
    Performs Quantile Distance Mapping (QDM) debiasing process on given data based on data from a given histroical
    period and corresponding observational data. Model data should include both historical and future data. 
    """

    # Make copy of mod_loc to plug debiased data into
    template = mod.copy(deep = True)

    # Select first and last day in dataset
    first_date = pd.to_datetime(mod.isel(time = 0).time.values)
    last_date = pd.to_datetime(mod.isel(time = -1).time.values)

    # Create date range that spans a calendar year (select a year that is a leap year)
    dates = pd.date_range(start = f"1988-{first_date.strftime('%m-%d')}", end = f"1988-{last_date.strftime('%m-%d')}", freq = 'D') 

    for date in dates:
        # Apply bias correction for single date
        logger.info(f'Date type: {type(date)}')

        # Debias data for given day of year
        if period == 'historical':
            # Debias historical data in isolation
            day_window = int(kwargs.get('day_window'))
            debiased_doy = vect_app_hist(obs, hist, var, date, day_window)

        elif period == 'future':
            # Unpack extra parameters for future period
            day_window = int(kwargs.get('day_window'))
            bias_type = kwargs.get('bias_type')
            dry_day_threshold = float(kwargs.get('dry_day_threshold'))

            # Debiasing future data
            debiased_doy = vect_app_fut(obs, hist, mod, var, date, day_window, bias_type, dry_day_threshold)

        else:
            debiased_doy = None
            logger.error('Invaild period selected. Please select either historical or future.')

        # Exit out of function if Nans occur
        if debiased_doy is None:
            logger.error(f'Error detected in dataset. See log above for more information.')
            return None

        # Check that variable bounds are within a physically reasonable limit
        if var == 'pr':
            # Replace negative precipitation values with zeros
            pr_cond = (debiased_doy >= 0)
            debiased_doy = np.where(pr_cond, debiased_doy, 0)

            # Trigger assertion error if negative precip values still exist
            assert np.all(debiased_doy >= 0)
            logger.success('Negative precipitation values removed!')
            logger.info(debiased_doy)

        elif var == 'sph':
            # Bound lower limit of specific humidity to zero
            min_cond = (debiased_doy >= 0)
            debiased_doy = np.where(min_cond, debiased_doy, 0)  

            # Bound upper limit of specific humidity to 1 kg kg-1 or 100% pure water
            max_cond = (debiased_doy <= 1.0)
            debiased_doy = np.where(max_cond, debiased_doy, 1.0)

            # Trigger assertion error if boundary conditions are violated
            assert np.all((debiased_doy >= 0) & (debiased_doy <= 1.0))
            logger.success('Specific humidity values successfully bounded!')
            logger.info(debiased_doy)

        elif var == 'srad':
            # Pull lat and lon values from model data
            lat_vals = mod.isel(time = 0)['lat'].values
            lon_vals = mod.isel(time = 0)['lon'].values

            # Calculate min and max solar radiation values
            # Note: date has to be converted to day of year integer value
            min_vals = calculate_daily_solar_radiation(lat_vals, lon_vals, date.dayofyear, cloud_cover_fraction = 1)
            max_vals = calculate_daily_solar_radiation(lat_vals, lon_vals, date.dayofyear)

            # Broadcast 2D array of min and max values to a 3D array to match debiased_doy 
            # Note: min and max values should be the same across the time dimension because DOY is the same while the year itself changes
            time_len = debiased_doy.shape[0] # Broadcast min and max array across 85 year time dim (85 years of the same doy)
            logger.info(f'Time length: {time_len}')
            min_expanded = np.broadcast_to(min_vals, (time_len, *min_vals.shape))
            logger.info(f'Min expanded shape: {min_expanded.shape}')
            max_expanded = np.broadcast_to(max_vals, (time_len, *max_vals.shape))
            logger.info(f'Max expanded shape: {max_expanded.shape}')

            # Mask debiased_doy for min and max values
            min_cond = (debiased_doy > min_expanded)
            debiased_doy = np.where(min_cond, debiased_doy, min_expanded)

            max_cond = (debiased_doy < max_expanded)
            debiased_doy = np.where(max_cond, debiased_doy, max_expanded)

            # Trigger assertion error if boundary conditions are violated
            assert np.all((debiased_doy >= min_expanded) & (debiased_doy <= max_expanded))
            logger.success('Short wave radiation values successfully bounded!')
            logger.info(debiased_doy)
            
        # Pull month and day from date
        day = int(date.strftime('%d'))
        month = int(date.strftime('%m'))

        # Plug in debiased data
        mask = (template.time.dt.month == month) & (template.time.dt.day == day)
        template[var].data[mask] = debiased_doy 
        logger.info(f'Debiased data for {date.strftime("%m-%d")} added to dataset!')

        # Back into data's bias to ensure that the bias corrected data doesn't equal to mod data
        temp_masked = template[var].where(mask, drop = True)
        mod_masked = mod[var].where(mask, drop = True)
        bias = mod_masked - temp_masked # Back into data's bias
        logger.info(f'bias type: {type(bias)}')

        # Create boolean to check if bias is all zeros
        if isinstance(bias, xr.Dataset):
            is_all_zeros = (bias[var] == 0).all().item() # Returns True if every single value is zero
            bias = bias[var]
        elif isinstance(bias, xr.DataArray): 
            # Expects bias to be xr.DataArray
            is_all_zeros = (bias == 0).all().item() # Returns True if every single value is zero
        else: 
            logger.error(f'Unexpected data type for bias: {type(bias)}')
            return None

        # Ensure that bias is not all zeros
        if is_all_zeros: # Triggers if set to true (meaning the data is only zeros)
            logger.info(bias)
            logger.error('Bias corrected data was not successfully applied to dataset. Data is identical to raw model data.')
            return None
        else:
            logger.info(f'Bias for {date.strftime("%m-%d")} successfully verified and saved to dataset.')

        # Close unnecessay datasets
        temp_masked.close()
        mod_masked.close()

    return template

# ======================
# ---- Entry Point ----
# ======================

if __name__ == '__main__':
    # Track program time in log files
    start = time.perf_counter()
    logger.info(f'Beginning execution of QDM debiasing for {os.environ.get("variable")}.')

    # Pull inputs from slurm script
    var = os.environ.get("variable")
    domain = os.environ.get("domain")
    WRF_in = os.environ.get("WRF_in")
    MET_in = os.environ.get("MET_in")
    save = os.environ.get("save")
  
    # Open datasets
    obs_path = glob.glob(str(current_dir / 'gridMET' / f'*{var}*.nc'))
    obs = xr.open_dataset(obs_path[0], decode_times = True)

    # Only pull in corrected model wind data if appicable
    if var == 'uas' or var == 'vas':
        mod_path = glob.glob(str(current_dir / 'daily' / f'*{var}_correct*.nc'))

    # Other variables don't need to scan for corrected data
    else:
        mod_path = glob.glob(str(current_dir / 'daily' / f'*{var}*.nc'))

    mod = xr.open_dataset(mod_path[0], decode_times = True)

    # Slice model data down to historical and future period respectively
    hist = mod.sel(time = slice('1985-01-01', '2014-12-31'))
    fut = mod.sel(time = slice('2015-01-01', '2099-12-31'))

    fut_config = {
        'day_window' : int(os.environ.get("day_running_window")),
        'bias_type' : os.environ.get("bias_type"),
        'dry_day_threshold' : float(os.environ.get("dry_day_threshold"))
    }

    # Pass datasets to debiaser 
    debiased_fut = QDM(obs, hist, fut, var, period = 'future', **fut_config)

    # Intermediate save for future data
    if save:
        # Create output directory to store new cleaned files
        output_dir = current_dir / 'wrfout'
        os.makedirs(output_dir, exist_ok = True) # Don't make if it already exists

        # Generate save name for debiased data
        debiased_fut_path = os.path.join(output_dir, f'wrfout_GSLBIP_multimodel_ssp245_{var}_2015-2099_test.nc')
    
        # Save data to netCDF file
        debiased_fut.to_netcdf(debiased_fut_path)
        logger.success(f'Future files saved to: {debiased_fut_path}')

    # Close out of unnecessary data
    debiased_fut.close()

    hist_config = {
        'day_window' : int(os.environ.get("day_running_window"))
    }

    # Pass datasets to debiaser 
    debiased_hist = QDM(obs, hist, hist, var, period = 'historical', **hist_config)

    if save:
        # Create output directory to store new cleaned files
        output_dir = current_dir / 'wrfout'
        os.makedirs(output_dir, exist_ok = True) # Don't make if it already exists

        # Generate save name for debiased data
        debiased_hist_path = os.path.join(output_dir, f'wrfout_GSLBIP_multimodel_ssp245_{var}_1985-2014_test.nc')

        # Save data to netCDF file
        debiased_hist.to_netcdf(debiased_hist_path)
        logger.success(f'Historical files saved to: {debiased_hist_path}')

    # Close out of data
    debiased_hist.close()

    # Report of runtime at completion 
    logger.success(f'Debiasing process completed!')
    elapsed = time.perf_counter() - start

    if elapsed < 60: 
        logger.info(f'Total runtime: {elapsed:.4f} sec')
    elif elapsed < 3600:
        logger.info(f'Total runtime: {elapsed / 60:.2f} min')
    else:
        logger.info(f'Total runtime: {elapsed / 3600:.2f} hr')

    # Force script to stop running once code is finished
    sys.exit(0)
