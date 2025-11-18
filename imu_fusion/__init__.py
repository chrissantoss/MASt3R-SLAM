"""
IMU Fusion Module for MASt3R-SLAM

This module provides tools for processing IMU data for visual-inertial SLAM integration.
It includes components for:
1. IMU data parsing and preprocessing
2. IMU-camera extrinsic calibration
3. IMU-camera synchronization
4. IMU preintegration between frames
5. IMU calibration (bias estimation)
"""

# IMU parsing and preprocessing
from .imu_parser import (
    parse_imu_log, 
    detect_column_format, 
    convert_to_camera_frame,
    get_gravity_aligned_data
)

# IMU-camera extrinsic calibration
from .extrinsics import IMUCameraExtrinsics

from .calibration_pipeline import CalibrationPipeline

# IMU calibration
from .calibration import (
    optimize_imu_parameters,
    apply_calibration,
    save_calibration,
    load_calibration,
    estimate_gravity_from_static_period,
    dataframe_to_tensors
    )

# IMU-camera synchronization
from .synchronization import (
    find_closest_imu_indices,
    interpolate_imu_at_frame,
    synchronize_imu_to_frames,
    get_imu_window_for_frame,
    apply_time_offset,
    estimate_time_offset
)

# IMU preintegration
from .preintegration import (
    PreintegratedIMU,
    preintegrate_imu,
    preintegrate_between_frames
)

__version__ = "1.0.0"
__all__ = [
    # IMU parsing
    "parse_imu_log", 
    "detect_column_format", 
    "convert_to_camera_frame",
    "get_gravity_aligned_data",
    
    # IMU-camera extrinsics
    "IMUCameraExtrinsics",
    
    # IMU calibration
    "optimize_imu_parameters",
    "apply_calibration",
    "save_calibration",
    "load_calibration",
    "estimate_gravity_from_static_period",
    "dataframe_to_tensors",
    
    # IMU-camera synchronization
    "find_closest_imu_indices",
    "interpolate_imu_at_frame",
    "synchronize_imu_to_frames",
    "get_imu_window_for_frame",
    "apply_time_offset",
    "estimate_time_offset",
    
    # IMU preintegration
    "PreintegratedIMU",
    "preintegrate_imu",
    "preintegrate_between_frames"
] 