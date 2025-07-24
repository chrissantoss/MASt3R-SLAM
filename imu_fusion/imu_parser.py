import pandas as pd
import numpy as np
import logging
from typing import Optional, Dict, List, Tuple, Any

logging.basicConfig(level=logging.INFO) # Set logging level to INFO
logger = logging.getLogger(__name__)

def detect_column_format(df: pd.DataFrame) -> Dict[str, str]:
    """
    Auto-detect the IMU data column format and return a mapping to standard names.
    Supports both generic format (accel_x/y/z, gyro_x/y/z) and PX4/drone format.
    """
    column_mapping = {}
    
    # Check for timestamp column
    timestamp_candidates = ['timestamp', 'time', 't']
    for candidate in timestamp_candidates:
        if candidate in df.columns:
            column_mapping['timestamp'] = candidate
            break
    
    # Check for accelerometer columns
    if all(col in df.columns for col in ['accel_x', 'accel_y', 'accel_z']):
        # Generic format
        column_mapping.update({
            'accel_x': 'accel_x',
            'accel_y': 'accel_y', 
            'accel_z': 'accel_z'
        })
    elif all(col in df.columns for col in ['accelerometer_m_s2[0]', 'accelerometer_m_s2[1]', 'accelerometer_m_s2[2]']):
        # PX4/drone format
        column_mapping.update({
            'accel_x': 'accelerometer_m_s2[0]',
            'accel_y': 'accelerometer_m_s2[1]',
            'accel_z': 'accelerometer_m_s2[2]'
        })
    
    # Check for gyroscope columns
    if all(col in df.columns for col in ['gyro_x', 'gyro_y', 'gyro_z']):
        # Generic format
        column_mapping.update({
            'gyro_x': 'gyro_x',
            'gyro_y': 'gyro_y',
            'gyro_z': 'gyro_z'
        })
    elif all(col in df.columns for col in ['gyro_rad[0]', 'gyro_rad[1]', 'gyro_rad[2]']):
        # PX4/drone format
        column_mapping.update({
            'gyro_x': 'gyro_rad[0]',
            'gyro_y': 'gyro_rad[1]',
            'gyro_z': 'gyro_rad[2]'
        })
    
    return column_mapping

def parse_imu_log(filepath: str, auto_detect: bool = True) -> Optional[pd.DataFrame]:
    """
    Parse a timestamped IMU log file (CSV or TXT) containing accelerometer and gyroscope data.
    
    Supports multiple formats:
    - Generic: timestamp, accel_x, accel_y, accel_z, gyro_x, gyro_y, gyro_z
    - PX4/Drone: timestamp, accelerometer_m_s2[0-2], gyro_rad[0-2]
    
    Note: This function parses IMU data in the IMU's local coordinate frame.
    To transform to the camera frame, use the convert_to_camera_frame function
    with the appropriate extrinsic calibration.
    
    Args:
        filepath: Path to the IMU log file
        auto_detect: If True, automatically detect column format
    
    Returns:
        pandas DataFrame with standardized column names, or None if parsing fails
    """
    try:
        df = pd.read_csv(filepath, sep=None, engine='python')
    except Exception as e:
        logger.error(f"Failed to read IMU log file '{filepath}': {e}")
        return None

    if auto_detect:
        column_mapping = detect_column_format(df)
        
        # Check if we found all required columns
        required_std_cols = ['timestamp', 'accel_x', 'accel_y', 'accel_z', 'gyro_x', 'gyro_y', 'gyro_z']
        missing_cols = [col for col in required_std_cols if col not in column_mapping]
        
        if missing_cols:
            logger.error(f"Could not find columns for: {missing_cols} in IMU log file '{filepath}'")
            logger.error(f"Available columns: {list(df.columns)}")
            return None
        
        # Rename columns to standard format
        df_renamed = df[list(column_mapping.values())].copy()
        df_renamed.columns = list(column_mapping.keys())
        df = df_renamed
        
        logger.info(f"Auto-detected column format: {column_mapping}")
    else:
        # Original validation for generic format
        required_cols = ['timestamp', 'accel_x', 'accel_y', 'accel_z', 'gyro_x', 'gyro_y', 'gyro_z']
        for col in required_cols:
            if col not in df.columns:
                logger.error(f"Missing required column '{col}' in IMU log file '{filepath}'")
                return None

    # Drop rows with missing values
    n_missing = df.isnull().sum().sum()
    if n_missing > 0:
        logger.warning(f"IMU log file '{filepath}' contains {n_missing} missing values. Dropping incomplete rows.")
        df = df.dropna()

    # Ensure timestamps are sorted
    if not df['timestamp'].is_monotonic_increasing:
        logger.warning(f"Timestamps in '{filepath}' are not sorted. Sorting by timestamp.")
        df = df.sort_values('timestamp').reset_index(drop=True)

    # Check for duplicate timestamps
    n_duplicates = df.duplicated(subset=['timestamp']).sum()
    if n_duplicates > 0:
        logger.warning(f"IMU log file '{filepath}' contains {n_duplicates} duplicate timestamps. Keeping first occurrence.")
        df = df.drop_duplicates(subset=['timestamp'], keep='first')

    # Convert timestamps to seconds if they appear to be in microseconds
    if df['timestamp'].max() > 1e10:
        logger.info(f"Converting timestamps from microseconds to seconds")
        df['timestamp'] = df['timestamp'] / 1e6
    elif df['timestamp'].mean() > 1e6:
        # Handle relative timestamps in microseconds (like PX4 logs)
        logger.info(f"Converting relative timestamps from microseconds to seconds")
        first_timestamp = df['timestamp'].iloc[0]
        df['timestamp'] = (df['timestamp'] - first_timestamp) / 1e6

    logger.info(f"Parsed IMU log file '{filepath}' with {len(df)} entries.")
    logger.info(f"Timestamp range: {df['timestamp'].min():.3f} to {df['timestamp'].max():.3f} seconds")
    
    # Calculate data rate more robustly
    if len(df) > 1:
        duration = df['timestamp'].max() - df['timestamp'].min()
        if duration > 0:
            data_rate = (len(df) - 1) / duration
            logger.info(f"Data rate: {data_rate:.1f} Hz")
        else:
            logger.warning("All timestamps are identical - cannot calculate data rate")
    else:
        logger.warning("Not enough data points to calculate data rate")
    
    # Add a note about the coordinate frame
    logger.info("IMU data is in the IMU's local coordinate frame, not the camera frame")
    logger.info("Use convert_to_camera_frame() to transform to the camera frame if needed")
    
    return df

def convert_to_camera_frame(imu_df: pd.DataFrame, extrinsics=None) -> pd.DataFrame:
    """
    Convert IMU measurements from the IMU frame to the camera frame using
    extrinsic calibration.
    
    Note: As specified in the project requirements, the IMU is rigidly mounted to the camera,
    but the extrinsic calibration is unknown. This function uses the provided extrinsics
    (or default identity transformation if none provided) to transform the data.
    
    Args:
        imu_df: DataFrame with IMU measurements in the IMU frame
        extrinsics: IMUCameraExtrinsics object or None (uses identity if None)
    
    Returns:
        DataFrame with IMU measurements transformed to the camera frame
    """
    # Import here to avoid circular imports
    from .extrinsics import IMUCameraExtrinsics
    
    # Create a copy of the input DataFrame
    cam_df = imu_df.copy()
    
    # Use default extrinsics if none provided
    if extrinsics is None:
        extrinsics = IMUCameraExtrinsics()
        logger.warning("No extrinsic calibration provided, using default (identity transformation)")
    
    # Extract accelerometer and gyroscope data as arrays
    accel = imu_df[['accel_x', 'accel_y', 'accel_z']].values
    gyro = imu_df[['gyro_x', 'gyro_y', 'gyro_z']].values
    
    # Transform to camera frame
    transformed = extrinsics.transform_imu_to_camera({
        'accel': accel,
        'gyro': gyro
    })
    
    # Update the DataFrame with transformed values
    cam_df[['accel_x', 'accel_y', 'accel_z']] = transformed['accel']
    cam_df[['gyro_x', 'gyro_y', 'gyro_z']] = transformed['gyro']
    
    # Add metadata columns to indicate the frame
    cam_df['coordinate_frame'] = 'camera'
    
    logger.info(f"Transformed IMU data from IMU frame to camera frame using provided extrinsics")
    if not extrinsics.is_calibrated:
        logger.warning("Using uncalibrated extrinsics - results may not be accurate")
    
    return cam_df

def get_gravity_aligned_data(imu_df: pd.DataFrame, window_size: int = 100) -> Tuple[np.ndarray, float]:
    """
    Estimate the gravity direction from static periods in the IMU data.
    This can be useful for initial alignment between IMU and camera frames.
    
    Args:
        imu_df: DataFrame with IMU measurements
        window_size: Size of the window to use for detecting static periods
    
    Returns:
        Tuple of (gravity_direction, confidence)
    """
    # Extract accelerometer data
    accel = imu_df[['accel_x', 'accel_y', 'accel_z']].values
    
    # Calculate the variance of acceleration magnitude in sliding windows
    accel_mag = np.linalg.norm(accel, axis=1)
    var_windows = []
    
    for i in range(len(accel_mag) - window_size):
        window = accel_mag[i:i+window_size]
        var_windows.append((i, np.var(window)))
    
    # Find the window with minimum variance (most likely static)
    if not var_windows:
        logger.warning("Not enough data for gravity alignment")
        return np.array([0, 0, -9.81]), 0.0
        
    min_var_idx = min(var_windows, key=lambda x: x[1])[0]
    static_window = accel[min_var_idx:min_var_idx+window_size]
    
    # Average the acceleration in the static window to estimate gravity
    gravity = np.mean(static_window, axis=0)
    gravity_mag = np.linalg.norm(gravity)
    
    # Normalize to standard gravity
    if gravity_mag > 0:
        gravity = gravity / gravity_mag * 9.81
    else:
        gravity = np.array([0, 0, -9.81])  # Default if we can't estimate
    
    # Calculate confidence based on variance
    min_variance = min(var_windows, key=lambda x: x[1])[1]
    confidence = max(0, min(1, 1.0 - min_variance/gravity_mag))
    
    logger.info(f"Estimated gravity direction: {gravity}, confidence: {confidence:.2f}")
    return gravity, confidence

