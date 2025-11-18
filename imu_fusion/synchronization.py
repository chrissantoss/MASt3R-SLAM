"""
IMU-Camera Synchronization Module

This module provides functions for synchronizing IMU data with camera frames,
which is necessary for visual-inertial fusion in SLAM systems.
"""

import numpy as np
import pandas as pd
import logging
from typing import Dict, List, Tuple, Optional, Any, Union
import matplotlib.pyplot as plt
from scipy import signal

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
                       motion_data: Optional[np.ndarray] = None,
                       method: str = 'correlation',
                       max_offset: float = 1.0,
                       visualize: bool = False) -> float:
    """
    Estimate the time offset between IMU and camera timestamps.
    
    This function uses correlation between motion signals to estimate the time offset
    between IMU and camera data. It works by finding the time shift that maximizes
    the correlation between the IMU signal and the camera motion signal.
    
    Args:
        imu_df: DataFrame with IMU data
        frame_timestamps: Array of camera frame timestamps
        motion_data: Optional array of camera motion estimates (e.g., from visual odometry)
                    Shape should be (n_frames, n_dims) where n_dims is the motion dimensionality
        method: Method to use for estimation ('correlation' or 'optimization')
        max_offset: Maximum time offset to consider (in seconds)
        visualize: Whether to visualize the correlation results
    
    Returns:
        Estimated time offset (positive means IMU is ahead of camera)
    """
    # Extract IMU data
    imu_timestamps = imu_df['timestamp'].values
    
    # If no motion data is provided, we can't use correlation
    if motion_data is None:
        logger.warning("No camera motion data provided, using simple heuristic")
        
        # Simple heuristic: use the difference between first timestamps
        # This assumes the sequences start at the same time
        offset = imu_timestamps[0] - frame_timestamps[0]
        
        logger.info(f"Estimated time offset using first timestamps: {offset:.6f}s")
        return offset
    
    if method == 'correlation':
        # Resample IMU data to a regular grid for correlation
        # Use gyroscope data as it's more responsive to motion
        gyro_mag = np.sqrt(
            imu_df['gyro_x'].values**2 + 
            imu_df['gyro_y'].values**2 + 
            imu_df['gyro_z'].values**2
        )
        
        # Compute motion magnitude from camera motion data
        if motion_data.shape[1] >= 3:  # If we have rotation data
            cam_motion_mag = np.sqrt(np.sum(motion_data[:, :3]**2, axis=1))
        else:
            cam_motion_mag = np.sqrt(np.sum(motion_data**2, axis=1))
        
        # Resample both signals to a common time grid
        # Use the higher of the two sampling rates
        imu_dt = np.median(np.diff(imu_timestamps))
        cam_dt = np.median(np.diff(frame_timestamps))
        dt = min(imu_dt, cam_dt) / 2  # Use half the minimum for better resolution
        
        # Create common time grid
        t_min = min(imu_timestamps[0], frame_timestamps[0])
        t_max = max(imu_timestamps[-1], frame_timestamps[-1])
        common_times = np.arange(t_min, t_max, dt)
        
        # Resample IMU signal
        imu_interp = np.interp(common_times, imu_timestamps, gyro_mag)
        
        # Resample camera signal
        cam_interp = np.interp(common_times, frame_timestamps, cam_motion_mag)
        
        # Normalize signals
        imu_interp = (imu_interp - np.mean(imu_interp)) / np.std(imu_interp)
        cam_interp = (cam_interp - np.mean(cam_interp)) / np.std(cam_interp)
        
        # Compute cross-correlation
        max_offset_samples = int(max_offset / dt)
        correlation = signal.correlate(imu_interp, cam_interp, mode='same')
        lags = signal.correlation_lags(len(imu_interp), len(cam_interp), mode='same')
        lags = lags * dt  # Convert to seconds
        
        # Find the lag with maximum correlation
        # Only consider lags within the max_offset range
        valid_indices = np.where(np.abs(lags) <= max_offset)[0]
        valid_correlation = correlation[valid_indices]
        valid_lags = lags[valid_indices]
        
        if len(valid_correlation) == 0:
            logger.warning(f"No valid correlation found within max_offset={max_offset}s")
            return 0.0
        
        max_idx = np.argmax(valid_correlation)
        offset = valid_lags[max_idx]
        
        # Visualize if requested
        if visualize:
            plt.figure(figsize=(12, 8))
            
            # Plot signals
            plt.subplot(211)
            plt.plot(common_times, imu_interp, label='IMU Signal')
            plt.plot(common_times, cam_interp, label='Camera Signal')
            plt.xlabel('Time (s)')
            plt.ylabel('Normalized Signal')
            plt.legend()
            plt.title('IMU and Camera Motion Signals')
            
            # Plot correlation
            plt.subplot(212)
            plt.plot(valid_lags, valid_correlation)
            plt.axvline(x=offset, color='r', linestyle='--', 
                      label=f'Estimated Offset: {offset:.6f}s')
            plt.xlabel('Lag (s)')
            plt.ylabel('Correlation')
            plt.legend()
            plt.title('Cross-Correlation')
            
            plt.tight_layout()
            plt.savefig('time_offset_correlation.png')
            logger.info("Saved correlation visualization to time_offset_correlation.png")
        
        logger.info(f"Estimated time offset using correlation: {offset:.6f}s")
        return offset
        
    elif method == 'optimization':
        logger.warning("Optimization method not fully implemented, using correlation instead")
        return estimate_time_offset(imu_df, frame_timestamps, motion_data, 
                                  method='correlation', max_offset=max_offset)
    else:
        logger.error(f"Unknown method: {method}")
        return 0.0

def verify_synchronization(imu_df: pd.DataFrame, 
                         frame_timestamps: np.ndarray,
                         motion_data: Optional[np.ndarray] = None,
                         time_offset: float = 0.0) -> Dict[str, Any]:
    """
    Verify the synchronization between IMU and camera data.
    
    Args:
        imu_df: DataFrame with IMU data
        frame_timestamps: Array of camera frame timestamps
        motion_data: Optional array of camera motion estimates
        time_offset: Time offset to apply to IMU timestamps
    
    Returns:
        Dictionary with synchronization quality metrics
    """
    # Apply time offset to IMU data
    corrected_imu_df = apply_time_offset(imu_df, time_offset)
    
    # Check timestamp coverage
    imu_start = corrected_imu_df['timestamp'].min()
    imu_end = corrected_imu_df['timestamp'].max()
    cam_start = frame_timestamps.min()
    cam_end = frame_timestamps.max()
    
    # Calculate coverage metrics
    start_diff = abs(imu_start - cam_start)
    end_diff = abs(imu_end - cam_end)
    
    # Check if IMU data covers the entire camera sequence
    full_coverage = (imu_start <= cam_start) and (imu_end >= cam_end)
    
    # Calculate IMU sampling rate
    imu_dt = np.median(np.diff(corrected_imu_df['timestamp'].values))
    imu_rate = 1.0 / imu_dt if imu_dt > 0 else 0
    
    # Calculate camera frame rate
    cam_dt = np.median(np.diff(frame_timestamps))
    cam_rate = 1.0 / cam_dt if cam_dt > 0 else 0
    
    # Calculate synchronization quality metrics
    sync_quality = {
        'time_offset': time_offset,
        'imu_start': imu_start,
        'imu_end': imu_end,
        'cam_start': cam_start,
        'cam_end': cam_end,
        'start_diff': start_diff,
        'end_diff': end_diff,
        'full_coverage': full_coverage,
        'imu_rate': imu_rate,
        'cam_rate': cam_rate,
        'imu_samples': len(corrected_imu_df),
        'cam_frames': len(frame_timestamps)
    }
    
    # Log synchronization quality
    logger.info(f"Synchronization verification results:")
    logger.info(f"  Time offset: {time_offset:.6f}s")
    logger.info(f"  IMU time range: {imu_start:.3f}s - {imu_end:.3f}s ({imu_end-imu_start:.3f}s)")
    logger.info(f"  Camera time range: {cam_start:.3f}s - {cam_end:.3f}s ({cam_end-cam_start:.3f}s)")
    logger.info(f"  Start difference: {start_diff:.6f}s")
    logger.info(f"  End difference: {end_diff:.6f}s")
    logger.info(f"  Full coverage: {full_coverage}")
    logger.info(f"  IMU rate: {imu_rate:.1f} Hz")
    logger.info(f"  Camera rate: {cam_rate:.1f} Hz")
    
    return sync_quality 