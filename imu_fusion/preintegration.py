"""
IMU Preintegration Module

This module provides functions for preintegrating IMU measurements between camera frames,
which is necessary for efficient visual-inertial fusion in SLAM systems.

IMU preintegration combines multiple high-frequency IMU measurements into a single
relative motion constraint between consecutive frames, reducing computational complexity.
"""

import numpy as np
import pandas as pd
import logging
from typing import Dict, List, Tuple, Optional, Any, Union
from dataclasses import dataclass

logger = logging.getLogger(__name__)

# Check if PyPose is available for advanced preintegration
try:
    import pypose as pp
    import torch
    HAS_PYPOSE = True
except ImportError:
    HAS_PYPOSE = False
    logger.warning("PyPose is not available. Using numpy-based preintegration instead.")

@dataclass
class PreintegratedIMU:
    """
    Class to store preintegrated IMU measurements between two frames.
    """
    # Timestamps of the start and end frames
    start_timestamp: float
    end_timestamp: float
    
    # Preintegrated rotation (quaternion [w, x, y, z])
    delta_rotation: np.ndarray
    
    # Preintegrated velocity
    delta_velocity: np.ndarray
    
    # Preintegrated position
    delta_position: np.ndarray
    
    # Covariance of the preintegrated measurements
    covariance: np.ndarray
    
    # Number of IMU measurements used for preintegration
    num_measurements: int
    
    # Gravity direction in the initial frame
    gravity: np.ndarray = np.array([0, 0, -9.81])
    
    # Bias terms
    gyro_bias: np.ndarray = np.zeros(3)
    accel_bias: np.ndarray = np.zeros(3)

def skew_symmetric(v: np.ndarray) -> np.ndarray:
    """
    Create a skew-symmetric matrix from a 3D vector.
    
    Args:
        v: 3D vector
    
    Returns:
        3x3 skew-symmetric matrix
    """
    return np.array([
        [0, -v[2], v[1]],
        [v[2], 0, -v[0]],
        [-v[1], v[0], 0]
    ])

def quaternion_multiply(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """
    Multiply two quaternions.
    
    Args:
        q1: First quaternion [w, x, y, z]
        q2: Second quaternion [w, x, y, z]
    
    Returns:
        Result quaternion [w, x, y, z]
    """
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    
    w = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2
    x = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2
    y = w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2
    z = w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2
    
    return np.array([w, x, y, z])

def quaternion_from_rotation_matrix(R: np.ndarray) -> np.ndarray:
    """
    Convert a rotation matrix to a quaternion.
    
    Args:
        R: 3x3 rotation matrix
    
    Returns:
        Quaternion [w, x, y, z]
    """
    trace = np.trace(R)
    
    if trace > 0:
        S = np.sqrt(trace + 1.0) * 2
        w = 0.25 * S
        x = (R[2, 1] - R[1, 2]) / S
        y = (R[0, 2] - R[2, 0]) / S
        z = (R[1, 0] - R[0, 1]) / S
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        S = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        w = (R[2, 1] - R[1, 2]) / S
        x = 0.25 * S
        y = (R[0, 1] + R[1, 0]) / S
        z = (R[0, 2] + R[2, 0]) / S
    elif R[1, 1] > R[2, 2]:
        S = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        w = (R[0, 2] - R[2, 0]) / S
        x = (R[0, 1] + R[1, 0]) / S
        y = 0.25 * S
        z = (R[1, 2] + R[2, 1]) / S
    else:
        S = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        w = (R[1, 0] - R[0, 1]) / S
        x = (R[0, 2] + R[2, 0]) / S
        y = (R[1, 2] + R[2, 1]) / S
        z = 0.25 * S
    
    return np.array([w, x, y, z])

def rotation_matrix_from_quaternion(q: np.ndarray) -> np.ndarray:
    """
    Convert a quaternion to a rotation matrix.
    
    Args:
        q: Quaternion [w, x, y, z]
    
    Returns:
        3x3 rotation matrix
    """
    w, x, y, z = q
    
    return np.array([
        [1 - 2*y*y - 2*z*z, 2*x*y - 2*z*w, 2*x*z + 2*y*w],
        [2*x*y + 2*z*w, 1 - 2*x*x - 2*z*z, 2*y*z - 2*x*w],
        [2*x*z - 2*y*w, 2*y*z + 2*x*w, 1 - 2*x*x - 2*y*y]
    ])

def preintegrate_imu_numpy(imu_df: pd.DataFrame, 
                         start_timestamp: float, 
                         end_timestamp: float,
                         gravity: np.ndarray = np.array([0, 0, -9.81]),
                         accel_bias: np.ndarray = np.zeros(3),
                         gyro_bias: np.ndarray = np.zeros(3)) -> PreintegratedIMU:
    """
    Preintegrate IMU measurements between two timestamps using NumPy.
    
    Args:
        imu_df: DataFrame with IMU data
        start_timestamp: Start timestamp
        end_timestamp: End timestamp
        gravity: Gravity vector in the world frame
        accel_bias: Accelerometer bias
        gyro_bias: Gyroscope bias
    
    Returns:
        PreintegratedIMU object
    """
    # Filter IMU measurements between the two timestamps
    imu_window = imu_df[(imu_df['timestamp'] >= start_timestamp) & 
                       (imu_df['timestamp'] <= end_timestamp)].copy()
    
    if len(imu_window) < 2:
        logger.warning(f"Not enough IMU measurements between timestamps {start_timestamp:.6f} and {end_timestamp:.6f}")
        # Return identity preintegration
        return PreintegratedIMU(
            start_timestamp=start_timestamp,
            end_timestamp=end_timestamp,
            delta_rotation=np.array([1.0, 0.0, 0.0, 0.0]),  # Identity quaternion
            delta_velocity=np.zeros(3),
            delta_position=np.zeros(3),
            covariance=np.eye(9),  # 3x3 blocks for rotation, velocity, position
            num_measurements=0,
            gravity=gravity,
            gyro_bias=gyro_bias,
            accel_bias=accel_bias
        )
    
    # Sort by timestamp
    imu_window = imu_window.sort_values('timestamp')
    
    # Initialize preintegration variables
    delta_q = np.array([1.0, 0.0, 0.0, 0.0])  # Identity quaternion
    delta_v = np.zeros(3)
    delta_p = np.zeros(3)
    
    # Initialize covariance matrix (9x9)
    # [rotation, velocity, position]
    covariance = np.zeros((9, 9))
    
    # Process IMU measurements
    for i in range(len(imu_window) - 1):
        # Get current and next IMU measurements
        current = imu_window.iloc[i]
        next_imu = imu_window.iloc[i + 1]
        
        # Calculate time delta
        dt = next_imu['timestamp'] - current['timestamp']
        
        # Skip if time delta is too small
        if dt < 1e-10:
            continue
        
        # Get bias-corrected accelerometer and gyroscope measurements
        acc = np.array([current['accel_x'], current['accel_y'], current['accel_z']]) - accel_bias
        gyro = np.array([current['gyro_x'], current['gyro_y'], current['gyro_z']]) - gyro_bias
        
        # Convert gyro to quaternion
        angle = np.linalg.norm(gyro) * dt
        if angle < 1e-10:
            dq = np.array([1.0, 0.0, 0.0, 0.0])
        else:
            axis = gyro / np.linalg.norm(gyro)
            dq = np.array([np.cos(angle/2), axis[0]*np.sin(angle/2), 
                          axis[1]*np.sin(angle/2), axis[2]*np.sin(angle/2)])
        
        # Update rotation
        delta_q = quaternion_multiply(delta_q, dq)
        
        # Get rotation matrix
        R = rotation_matrix_from_quaternion(delta_q)
        
        # Update velocity and position
        delta_v = delta_v + R @ acc * dt
        delta_p = delta_p + delta_v * dt + 0.5 * R @ acc * dt * dt
        
        # Update covariance (simplified)
        # In a full implementation, this would include noise models for the IMU
        # and proper propagation of uncertainty
        J = np.eye(9)
        J[3:6, 0:3] = skew_symmetric(acc) * dt
        J[6:9, 0:3] = 0.5 * skew_symmetric(acc) * dt * dt
        J[6:9, 3:6] = np.eye(3) * dt
        
        # Simple noise model
        Q = np.eye(6) * 1e-4  # Simplified noise model
        
        # Propagate covariance
        covariance = J @ covariance @ J.T + np.block([
            [Q[:3, :3], np.zeros((3, 3))],
            [np.zeros((3, 3)), Q[3:, 3:]]
        ])
    
    return PreintegratedIMU(
        start_timestamp=start_timestamp,
        end_timestamp=end_timestamp,
        delta_rotation=delta_q,
        delta_velocity=delta_v,
        delta_position=delta_p,
        covariance=covariance,
        num_measurements=len(imu_window),
        gravity=gravity,
        gyro_bias=gyro_bias,
        accel_bias=accel_bias
    )

def preintegrate_imu_pypose(imu_df: pd.DataFrame, 
                          start_timestamp: float, 
                          end_timestamp: float,
                          gravity: np.ndarray = np.array([0, 0, -9.81]),
                          accel_bias: np.ndarray = np.zeros(3),
                          gyro_bias: np.ndarray = np.zeros(3)) -> PreintegratedIMU:
    """
    Preintegrate IMU measurements between two timestamps using PyPose.
    
    Args:
        imu_df: DataFrame with IMU data
        start_timestamp: Start timestamp
        end_timestamp: End timestamp
        gravity: Gravity vector in the world frame
        accel_bias: Accelerometer bias
        gyro_bias: Gyroscope bias
    
    Returns:
        PreintegratedIMU object
    """
    if not HAS_PYPOSE:
        logger.warning("PyPose is not available. Falling back to NumPy-based preintegration.")
        return preintegrate_imu_numpy(imu_df, start_timestamp, end_timestamp, 
                                    gravity, accel_bias, gyro_bias)
    
    # Filter IMU measurements between the two timestamps
    imu_window = imu_df[(imu_df['timestamp'] >= start_timestamp) & 
                       (imu_df['timestamp'] <= end_timestamp)].copy()
    
    if len(imu_window) < 2:
        logger.warning(f"Not enough IMU measurements between timestamps {start_timestamp:.6f} and {end_timestamp:.6f}")
        # Return identity preintegration
        return PreintegratedIMU(
            start_timestamp=start_timestamp,
            end_timestamp=end_timestamp,
            delta_rotation=np.array([1.0, 0.0, 0.0, 0.0]),  # Identity quaternion
            delta_velocity=np.zeros(3),
            delta_position=np.zeros(3),
            covariance=np.eye(9),  # 3x3 blocks for rotation, velocity, position
            num_measurements=0,
            gravity=gravity,
            gyro_bias=gyro_bias,
            accel_bias=accel_bias
        )
    
    # Sort by timestamp
    imu_window = imu_window.sort_values('timestamp')
    
    # Convert to PyTorch tensors
    device = torch.device('cpu')
    
    # Extract timestamps and calculate time deltas
    timestamps = torch.tensor(imu_window['timestamp'].values, device=device, dtype=torch.float32)
    dt = torch.diff(timestamps, dim=0)
    
    # Extract accelerometer and gyroscope measurements
    acc = torch.tensor(imu_window[['accel_x', 'accel_y', 'accel_z']].values[:-1], 
                      device=device, dtype=torch.float32)
    gyro = torch.tensor(imu_window[['gyro_x', 'gyro_y', 'gyro_z']].values[:-1], 
                       device=device, dtype=torch.float32)
    
    # Apply bias correction
    acc_bias = torch.tensor(accel_bias, device=device, dtype=torch.float32)
    gyro_bias = torch.tensor(gyro_bias, device=device, dtype=torch.float32)
    
    acc = acc - acc_bias
    gyro = gyro - gyro_bias
    
    # Initialize IMU integrator
    r0 = pp.identity_SO3(requires_grad=False)
    p0 = torch.zeros(3, device=device, requires_grad=False)
    v0 = torch.zeros(3, device=device, requires_grad=False)
    
    imu_integrator = pp.module.IMUPreintegrator(p0, r0, v0)
    
    # Reshape for batch processing
    dt = dt.unsqueeze(0).unsqueeze(-1)  # [1, N, 1]
    acc = acc.unsqueeze(0)  # [1, N, 3]
    gyro = gyro.unsqueeze(0)  # [1, N, 3]
    
    # Perform preintegration
    out = imu_integrator.integrate(dt, gyro=gyro, acc=acc)
    
    # Extract results
    delta_R = out['Dr'][0].detach().cpu().numpy()
    delta_v = out['Dv'][0].detach().cpu().numpy()
    delta_p = out['Dp'][0].detach().cpu().numpy()
    
    # Convert SO3 to quaternion
    delta_q = quaternion_from_rotation_matrix(delta_R)
    
    # Extract covariance (simplified)
    # In a real implementation, this would be properly computed by PyPose
    covariance = np.eye(9)
    
    return PreintegratedIMU(
        start_timestamp=start_timestamp,
        end_timestamp=end_timestamp,
        delta_rotation=delta_q,
        delta_velocity=delta_v,
        delta_position=delta_p,
        covariance=covariance,
        num_measurements=len(imu_window),
        gravity=gravity,
        gyro_bias=gyro_bias,
        accel_bias=accel_bias
    )

def preintegrate_imu(imu_df: pd.DataFrame, 
                   start_timestamp: float, 
                   end_timestamp: float,
                   use_pypose: bool = True,
                   gravity: np.ndarray = np.array([0, 0, -9.81]),
                   accel_bias: np.ndarray = np.zeros(3),
                   gyro_bias: np.ndarray = np.zeros(3)) -> PreintegratedIMU:
    """
    Preintegrate IMU measurements between two timestamps.
    
    Args:
        imu_df: DataFrame with IMU data
        start_timestamp: Start timestamp
        end_timestamp: End timestamp
        use_pypose: Whether to use PyPose for preintegration
        gravity: Gravity vector in the world frame
        accel_bias: Accelerometer bias
        gyro_bias: Gyroscope bias
    
    Returns:
        PreintegratedIMU object
    """
    if use_pypose and HAS_PYPOSE:
        return preintegrate_imu_pypose(imu_df, start_timestamp, end_timestamp, 
                                     gravity, accel_bias, gyro_bias)
    else:
        return preintegrate_imu_numpy(imu_df, start_timestamp, end_timestamp, 
                                    gravity, accel_bias, gyro_bias)

def preintegrate_between_frames(imu_df: pd.DataFrame, 
                              frame_timestamps: np.ndarray,
                              use_pypose: bool = True,
                              gravity: np.ndarray = np.array([0, 0, -9.81]),
                              accel_bias: np.ndarray = np.zeros(3),
                              gyro_bias: np.ndarray = np.zeros(3)) -> List[PreintegratedIMU]:
    """
    Preintegrate IMU measurements between consecutive frames.
    
    Args:
        imu_df: DataFrame with IMU data
        frame_timestamps: Array of camera frame timestamps
        use_pypose: Whether to use PyPose for preintegration
        gravity: Gravity vector in the world frame
        accel_bias: Accelerometer bias
        gyro_bias: Gyroscope bias
    
    Returns:
        List of PreintegratedIMU objects
    """
    preintegrated_measurements = []
    
    for i in range(len(frame_timestamps) - 1):
        start_ts = frame_timestamps[i]
        end_ts = frame_timestamps[i + 1]
        
        preint = preintegrate_imu(imu_df, start_ts, end_ts, use_pypose, 
                                gravity, accel_bias, gyro_bias)
        
        preintegrated_measurements.append(preint)
    
    logger.info(f"Preintegrated IMU measurements between {len(frame_timestamps)} frames")
    
    return preintegrated_measurements 