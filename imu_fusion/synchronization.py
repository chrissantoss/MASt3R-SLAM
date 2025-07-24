"""
IMU-Camera Synchronization Module

This module provides functions for synchronizing IMU data with camera frames,
which is necessary for visual-inertial fusion in SLAM systems.
"""

import numpy as np
import pandas as pd
import logging
from typing import Dict, List, Tuple, Optional, Any, Union

logger = logging.getLogger(__name__)

def find_closest_imu_indices(imu_timestamps: np.ndarray, 
                           frame_timestamps: np.ndarray) -> Dict[int, List[int]]:
    """
    Find the indices of IMU measurements closest to each camera frame.
    
    Args:
        imu_timestamps: Array of IMU timestamps
        frame_timestamps: Array of camera frame timestamps
    
    Returns:
        Dictionary mapping frame indices to lists of IMU indices
    """
    frame_to_imu = {}
    
    # Ensure timestamps are sorted
    if not np.all(np.diff(imu_timestamps) >= 0):
        logger.warning("IMU timestamps are not monotonically increasing. Sorting...")
        sort_idx = np.argsort(imu_timestamps)
        imu_timestamps = imu_timestamps[sort_idx]
    
    if not np.all(np.diff(frame_timestamps) >= 0):
        logger.warning("Frame timestamps are not monotonically increasing. Sorting...")
        frame_timestamps = np.sort(frame_timestamps)
    
    # Find IMU measurements for each frame
    for i, frame_ts in enumerate(frame_timestamps):
        # Find the closest IMU measurement before the frame
        before_idx = np.searchsorted(imu_timestamps, frame_ts, side='right') - 1
        
        # Find the closest IMU measurement after the frame
        after_idx = np.searchsorted(imu_timestamps, frame_ts, side='right')
        
        # Handle edge cases
        if before_idx < 0:
            logger.warning(f"Frame {i} (ts={frame_ts:.6f}) has no IMU measurements before it")
            before_idx = 0
        
        if after_idx >= len(imu_timestamps):
            logger.warning(f"Frame {i} (ts={frame_ts:.6f}) has no IMU measurements after it")
            after_idx = len(imu_timestamps) - 1
        
        frame_to_imu[i] = [before_idx, after_idx]
    
    return frame_to_imu

def interpolate_imu_at_frame(imu_df: pd.DataFrame, 
                           frame_timestamp: float) -> Dict[str, float]:
    """
    Interpolate IMU measurements at a specific camera frame timestamp.
    
    Args:
        imu_df: DataFrame with IMU data
        frame_timestamp: Timestamp of the camera frame
    
    Returns:
        Dictionary with interpolated IMU measurements
    """
    # Extract timestamps
    timestamps = imu_df['timestamp'].values
    
    # Find the closest IMU measurements before and after the frame
    before_idx = np.searchsorted(timestamps, frame_timestamp, side='right') - 1
    after_idx = np.searchsorted(timestamps, frame_timestamp, side='right')
    
    # Handle edge cases
    if before_idx < 0:
        logger.warning(f"Frame (ts={frame_timestamp:.6f}) has no IMU measurements before it")
        return {
            'timestamp': frame_timestamp,
            'accel_x': imu_df.iloc[0]['accel_x'],
            'accel_y': imu_df.iloc[0]['accel_y'],
            'accel_z': imu_df.iloc[0]['accel_z'],
            'gyro_x': imu_df.iloc[0]['gyro_x'],
            'gyro_y': imu_df.iloc[0]['gyro_y'],
            'gyro_z': imu_df.iloc[0]['gyro_z'],
            'interpolated': False
        }
    
    if after_idx >= len(timestamps):
        logger.warning(f"Frame (ts={frame_timestamp:.6f}) has no IMU measurements after it")
        return {
            'timestamp': frame_timestamp,
            'accel_x': imu_df.iloc[-1]['accel_x'],
            'accel_y': imu_df.iloc[-1]['accel_y'],
            'accel_z': imu_df.iloc[-1]['accel_z'],
            'gyro_x': imu_df.iloc[-1]['gyro_x'],
            'gyro_y': imu_df.iloc[-1]['gyro_y'],
            'gyro_z': imu_df.iloc[-1]['gyro_z'],
            'interpolated': False
        }
    
    # Get the IMU measurements before and after the frame
    before = imu_df.iloc[before_idx]
    after = imu_df.iloc[after_idx]
    
    # Calculate interpolation factor
    t_before = before['timestamp']
    t_after = after['timestamp']
    
    # Avoid division by zero
    if t_before == t_after:
        alpha = 0.0
    else:
        alpha = (frame_timestamp - t_before) / (t_after - t_before)
    
    # Interpolate IMU measurements
    result = {
        'timestamp': frame_timestamp,
        'accel_x': before['accel_x'] + alpha * (after['accel_x'] - before['accel_x']),
        'accel_y': before['accel_y'] + alpha * (after['accel_y'] - before['accel_y']),
        'accel_z': before['accel_z'] + alpha * (after['accel_z'] - before['accel_z']),
        'gyro_x': before['gyro_x'] + alpha * (after['gyro_x'] - before['gyro_x']),
        'gyro_y': before['gyro_y'] + alpha * (after['gyro_y'] - before['gyro_y']),
        'gyro_z': before['gyro_z'] + alpha * (after['gyro_z'] - before['gyro_z']),
        'interpolated': True,
        'alpha': alpha
    }
    
    return result

def synchronize_imu_to_frames(imu_df: pd.DataFrame, 
                            frame_timestamps: np.ndarray,
                            interpolate: bool = True) -> pd.DataFrame:
    """
    Synchronize IMU data to camera frames.
    
    Args:
        imu_df: DataFrame with IMU data
        frame_timestamps: Array of camera frame timestamps
        interpolate: Whether to interpolate IMU measurements at frame timestamps
    
    Returns:
        DataFrame with synchronized IMU data for each frame
    """
    synchronized_data = []
    
    for i, frame_ts in enumerate(frame_timestamps):
        if interpolate:
            # Interpolate IMU measurements at frame timestamp
            sync_imu = interpolate_imu_at_frame(imu_df, frame_ts)
            sync_imu['frame_idx'] = i
            synchronized_data.append(sync_imu)
        else:
            # Find the closest IMU measurement to the frame
            timestamps = imu_df['timestamp'].values
            closest_idx = np.argmin(np.abs(timestamps - frame_ts))
            closest_imu = imu_df.iloc[closest_idx].to_dict()
            closest_imu['frame_idx'] = i
            closest_imu['interpolated'] = False
            synchronized_data.append(closest_imu)
    
    # Create DataFrame from synchronized data
    sync_df = pd.DataFrame(synchronized_data)
    
    logger.info(f"Synchronized {len(sync_df)} frames with IMU data")
    if interpolate:
        logger.info(f"Used interpolation for synchronization")
    else:
        logger.info(f"Used closest IMU measurement for synchronization")
    
    return sync_df

def get_imu_window_for_frame(imu_df: pd.DataFrame, 
                           frame_timestamp: float,
                           window_size: float = 0.1) -> pd.DataFrame:
    """
    Get a window of IMU measurements around a camera frame.
    
    Args:
        imu_df: DataFrame with IMU data
        frame_timestamp: Timestamp of the camera frame
        window_size: Size of the window in seconds (half before, half after)
    
    Returns:
        DataFrame with IMU measurements in the window
    """
    # Calculate window boundaries
    start_time = frame_timestamp - window_size / 2
    end_time = frame_timestamp + window_size / 2
    
    # Get IMU measurements in the window
    window_df = imu_df[(imu_df['timestamp'] >= start_time) & 
                      (imu_df['timestamp'] <= end_time)].copy()
    
    # Add relative timestamps
    window_df['relative_timestamp'] = window_df['timestamp'] - frame_timestamp
    
    logger.info(f"Selected {len(window_df)} IMU measurements in a {window_size:.3f}s window around frame timestamp {frame_timestamp:.6f}")
    
    return window_df

def apply_time_offset(imu_df: pd.DataFrame, offset: float) -> pd.DataFrame:
    """
    Apply a time offset to IMU timestamps to correct for synchronization errors.
    
    Args:
        imu_df: DataFrame with IMU data
        offset: Time offset to apply (positive means IMU is ahead of camera)
    
    Returns:
        DataFrame with corrected timestamps
    """
    corrected_df = imu_df.copy()
    corrected_df['timestamp'] = corrected_df['timestamp'] - offset
    
    logger.info(f"Applied time offset of {offset:.6f}s to IMU timestamps")
    
    return corrected_df

def estimate_time_offset(imu_df: pd.DataFrame, 
                       frame_timestamps: np.ndarray,
                       method: str = 'correlation') -> float:
    """
    Estimate the time offset between IMU and camera timestamps.
    
    Args:
        imu_df: DataFrame with IMU data
        frame_timestamps: Array of camera frame timestamps
        method: Method to use for estimation ('correlation' or 'optimization')
    
    Returns:
        Estimated time offset (positive means IMU is ahead of camera)
    """
    # This is a placeholder for a more sophisticated time offset estimation
    # In a real implementation, this would use correlation of motion signals
    # or optimization to find the best time offset
    
    logger.warning("Time offset estimation is not fully implemented")
    logger.info("Assuming time synchronization is accurate (offset = 0)")
    
    return 0.0 