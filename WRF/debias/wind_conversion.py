"""
Author: Sydney Smith
Date Created: Novemeber 29, 2026
"""

from datetime import datetime
from loguru import logger
import numpy as np
import os
from pathlib import Path
import sys
from wrf import uvmet
import xarray as xr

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
log_filename = datetime.now().strftime('log/%Y-%m-%d_%H-%M-%S_wind_conversion.log')

# Custom format for log prints
log_format = log_format = '<cyan>{time:HH:mm:ss}</cyan> | <level>{level:>8}</level> | <yellow>{name}</yellow>:<cyan>{function}</cyan>:line <magenta>{line}</magenta> - <level>{message}</level>'

# Removes the default stderr sink
logger.remove()  
# Anything above info to console
logger.add(sys.stderr, colorize = True, format = log_format, level = 'INFO') 
# Anything above debug to log file
logger.add(log_filename, colorize = False, format = log_format, level = 'DEBUG')
logger.debug(f'Log files saved to {log_path}')

# =====================
# ---- Functions ----
# =====================

def apply_uvmet(u, v):

    # Check for nans in both datasets
    if u['uas'].isnull().any() or v['vas'].isnull().any():
        logger.error('NANs detected in dataset.')
        logger.info(f'NaNs in u data: {float(u["uas"].isnull().sum().values)}')
        logger.info(u['uas'])
        logger.info(f'NaNs in v data: {float(v["vas"].isnull().sum().values)}')
        logger.info(v['vas'])
        return None

    else:
        cen_long = float(u.attrs['STAND_LON'])
        logger.info(f'cen_long: {cen_long}')

    # Calculate map's cone factor using equation from WRF-PY.uvmet
    rad_per_deg = np.pi / 180
    true_lat1 = u.attrs['TRUELAT1']
    true_lat2 = u.attrs['TRUELAT1']

    # If true_lat1 and true_lat2 are not too close together and true_lat2 is not at a pole
    if ((abs(true_lat1 - true_lat2) > 0.1) & (abs(true_lat2 - 90) > 0.1)):

        # Define the numerator and denominator for the equation
        cone_num = np.log(np.cos(true_lat1 * rad_per_deg)) - np.log(np.cos(true_lat2 * rad_per_deg))
        cone_denom = np.log(np.tan(45 - abs(true_lat1 / 2) * rad_per_deg)) - np.log(np.tan(45 - abs(true_lat2 / 2) * rad_per_deg))

        # Calculate cone factor
        cone = cone_num / cone_denom

    else:
        # If true_lat1 and true_lat2 are too close together or true_lat2 is at a pole the simplified cone factor calculation
        cone = np.sin(abs(true_lat1) * rad_per_deg)

    logger.info(f'cone factor: {cone}')

    # Pass input values into uvmet function
    wind = uvmet(u['uas'], v['vas'], u.lat.values[0], u.lon.values[0], cen_long, cone)

    # Create copy of dataset to avoid modifying original data
    u_copy = u.copy(deep = True)
    v_copy = v.copy(deep = True)

    # Seperate u and v components of wind and save to metadata from previous xr.dataset
    u_copy['uas'].data = wind[0].data
    v_copy['vas'].data = wind[1].data
    logger.info('Wind data corrected!')

    return u, v

# ======================
# ---- Entry Point ----
# ======================

if __name__ == '__main__':
    logger.info('Starting wind conversion script.')

    # Open wind datasets
    u_old = xr.open_dataset(current_dir / 'daily' / 'wrf_raw_GSLBIP_multimodel_ssp245_uas.nc')
    v_old = xr.open_dataset(current_dir / 'daily' / 'wrf_raw_GSLBIP_multimodel_ssp245_vas.nc')
    
    # Correct wind data
    u_hist_new, v_hist_new = apply_uvmet(u_old, v_old)

    # Create output directory to store new cleaned files
    output_dir = current_dir / 'daily'
    os.makedirs(output_dir, exist_ok = True) # Don't make if it already exists

    # Generate save name for debiased data
    u_path = os.path.join(output_dir, f'wrf_raw_GSLBIP_multimodel_ssp245_uas_corrected.nc')
    v_path = os.path.join(output_dir, f'wrf_raw_GSLBIP_multimodel_ssp245_vas_corrected.nc')

    # Save data to netCDF file
    u_hist_new.to_netcdf(u_path)
    v_hist_new.to_netcdf(v_path)
    logger.success(f'Files saved to: {u_path} and {v_path}')

