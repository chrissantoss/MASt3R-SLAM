"""
IMU Calibration Module

This module provides functions for calibrating IMU data, including:
- Estimating gravity direction
- Calculating accelerometer and gyroscope biases
- Optimizing IMU parameters using velocity constraints

The core optimization logic is adapted from IMU.py.
"""

import numpy as np
import pandas as pd
import torch
import logging
from typing import Dict, Any, Tuple, Optional

logger = logging.getLogger(__name__)

# Check if PyPose is available
try:
    import pypose as pp
    HAS_PYPOSE = True
except ImportError:
    HAS_PYPOSE = False
    logger.warning("PyPose is not available. IMU optimization functions will not work.")

def dataframe_to_tensors(imu_df: pd.DataFrame, device: torch.device = None) -> Dict[str, torch.Tensor]:
    """
    Convert IMU DataFrame to PyTorch tensors for optimization.
    
    Args:
        imu_df: DataFrame with IMU data
        device: PyTorch device (CPU or CUDA)
    
    Returns:
        Dictionary of PyTorch tensors
    """
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Extract accelerometer data
    acc0 = torch.tensor(imu_df['accel_x'].values, device=device, dtype=torch.float32)
    acc1 = torch.tensor(imu_df['accel_y'].values, device=device, dtype=torch.float32)
    acc2 = torch.tensor(imu_df['accel_z'].values, device=device, dtype=torch.float32)
    acc = torch.stack((acc0, acc1, acc2), dim=-1)
    
    # Extract gyroscope data
    gyro0 = torch.tensor(imu_df['gyro_x'].values, device=device, dtype=torch.float32)
    gyro1 = torch.tensor(imu_df['gyro_y'].values, device=device, dtype=torch.float32)
    gyro2 = torch.tensor(imu_df['gyro_z'].values, device=device, dtype=torch.float32)
    gyro = torch.stack((gyro0, gyro1, gyro2), dim=-1)
    
    # Extract timestamps
    timestamps = torch.tensor(imu_df['timestamp'].values, device=device, dtype=torch.float32)
    
    # Calculate time deltas (or use provided ones if available)
    if 'accelerometer_integral_dt' in imu_df.columns:
        acc_integral_dt = torch.tensor(imu_df['accelerometer_integral_dt'].values, 
                                       device=device, dtype=torch.float32)
    else:
        # Calculate time deltas from timestamps
        acc_integral_dt = torch.diff(timestamps, dim=0, prepend=timestamps[0:1])
        acc_integral_dt = torch.clamp(acc_integral_dt, min=1e-6)  # Avoid zero deltas
    
    if 'gyro_integral_dt' in imu_df.columns:
        gyro_integral_dt = torch.tensor(imu_df['gyro_integral_dt'].values, 
                                        device=device, dtype=torch.float32)
    else:
        gyro_integral_dt = acc_integral_dt.clone()
    
    return {
        'timestamps': timestamps,
        'acc': acc,
        'gyro': gyro,
        'acc_integral_dt': acc_integral_dt,
        'gyro_integral_dt': gyro_integral_dt
    }

def optimize_imu_parameters(imu_df: pd.DataFrame, 
                           iterations: int = 10000,
                           device: torch.device = None,
                           window_size: int = 200) -> Dict[str, np.ndarray]:
    """
    Optimize IMU parameters (gravity direction, accelerometer bias, gyroscope bias)
    using velocity constraints.
    
    Args:
        imu_df: DataFrame with IMU data
        iterations: Number of optimization iterations
        device: PyTorch device (CPU or CUDA)
        window_size: Number of samples to use for optimization
    
    Returns:
        Dictionary with optimized parameters
    """
    if not HAS_PYPOSE:
        logger.error("PyPose is required for IMU optimization. Please install it with 'pip install pypose'.")
        return {
            'gravity_direction': np.array([0, 0, -9.81]),
            'accelerometer_bias': np.zeros(3),
            'gyroscope_bias': np.zeros(3),
            'confidence': 0.0
        }
    
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    logger.info(f"Optimizing IMU parameters using {iterations} iterations on {device}...")
    
    # Convert DataFrame to tensors
    data = dataframe_to_tensors(imu_df, device)
    
    # Initialize optimization parameters
    grav_dir = torch.tensor([0.0, 0.0, 0.0, 1.0], device=device, requires_grad=True)
    acc_bias = torch.tensor([0.0, 0.0, 0.0], device=device, requires_grad=True)
    gyro_bias = torch.tensor([0.0, 0.0, 0.0], device=device, requires_grad=True)
    
    # Initialize IMU integrator
    r0 = pp.identity_SO3(requires_grad=False)
    p0 = torch.zeros(3, requires_grad=False)
    v0 = torch.zeros(3, requires_grad=False)
    imu_integrator = pp.module.IMUPreintegrator(p0, r0, v0)
    
    # Prepare data for optimization
    dt = data['acc_integral_dt'][None, :window_size, None]
    acc = data['acc'][None, :window_size, :]
    gyro = data['gyro'][None, :window_size, :]
    
    # Setup optimizer
    optimizer = torch.optim.Adam([grav_dir, acc_bias, gyro_bias], lr=1e-4)
    
    # Optimization loop
    torch.set_grad_enabled(True)
    best_loss = float('inf')
    best_params = None
    
    for i in range(iterations):
        optimizer.zero_grad()
        
        # Convert quaternion to SO3
        grav_dir_SO3 = pp.SO3(grav_dir)
        
        # Apply bias correction
        gyro_corr = gyro - gyro_bias[None, None, :]
        acc_corr = acc - acc_bias[None, None, :]
        
        # Integrate IMU measurements
        out = imu_integrator.integrate(dt, gyro=gyro_corr, acc=acc_corr, rot=grav_dir_SO3)
        dv_pred = out['Dv']
        
        # Loss function: minimize velocity change (static scene assumption)
        loss = torch.mean(dv_pred**2) + torch.mean(torch.abs(dv_pred))
        loss.backward(retain_graph=True)
        
        # Log progress
        if i % 1000 == 0:
            logger.info(f"Iteration {i}, Loss: {loss.item():.4f}")
            logger.info(f"  Gravity Dir: {grav_dir.data}")
            logger.info(f"  Acc Bias: {acc_bias.data}, Gyro Bias: {gyro_bias.data}")
        
        # Save best parameters
        if loss.item() < best_loss:
            best_loss = loss.item()
            best_params = {
                'gravity_direction': grav_dir.detach().cpu().numpy(),
                'accelerometer_bias': acc_bias.detach().cpu().numpy(),
                'gyroscope_bias': gyro_bias.detach().cpu().numpy(),
                'loss': loss.item()
            }
        
        optimizer.step()
        
        # Normalize gravity direction
        with torch.no_grad():
            grav_dir.data = grav_dir.data / torch.linalg.norm(grav_dir.data)
    
    # Convert to numpy arrays
    result = {
        'gravity_direction': best_params['gravity_direction'],
        'accelerometer_bias': best_params['accelerometer_bias'],
        'gyroscope_bias': best_params['gyroscope_bias'],
        'confidence': 1.0 - min(1.0, best_params['loss'] / 1e6)  # Normalize confidence
    }
    
    logger.info(f"Optimization complete. Final parameters:")
    logger.info(f"  Gravity Direction: {result['gravity_direction']}")
    logger.info(f"  Accelerometer Bias: {result['accelerometer_bias']}")
    logger.info(f"  Gyroscope Bias: {result['gyroscope_bias']}")
    logger.info(f"  Confidence: {result['confidence']:.4f}")
    
    return result

def apply_calibration(imu_df: pd.DataFrame, calibration_params: Dict[str, np.ndarray]) -> pd.DataFrame:
    """
    Apply calibration parameters to IMU data.
    
    Args:
        imu_df: DataFrame with IMU data
        calibration_params: Dictionary with calibration parameters
    
    Returns:
        DataFrame with calibrated IMU data
    """
    # Create a copy of the input DataFrame
    calibrated_df = imu_df.copy()
    
    # Extract calibration parameters
    acc_bias = calibration_params['accelerometer_bias']
    gyro_bias = calibration_params['gyroscope_bias']
    
    # Apply bias correction
    calibrated_df['accel_x'] = calibrated_df['accel_x'] - acc_bias[0]
    calibrated_df['accel_y'] = calibrated_df['accel_y'] - acc_bias[1]
    calibrated_df['accel_z'] = calibrated_df['accel_z'] - acc_bias[2]
    
    calibrated_df['gyro_x'] = calibrated_df['gyro_x'] - gyro_bias[0]
    calibrated_df['gyro_y'] = calibrated_df['gyro_y'] - gyro_bias[1]
    calibrated_df['gyro_z'] = calibrated_df['gyro_z'] - gyro_bias[2]
    
    # Add metadata columns
    calibrated_df['is_calibrated'] = True
    calibrated_df['calibration_confidence'] = calibration_params.get('confidence', 1.0)
    
    logger.info(f"Applied calibration to IMU data with confidence: {calibration_params.get('confidence', 1.0):.4f}")
    
    return calibrated_df

def save_calibration(calibration_params: Dict[str, np.ndarray], filepath: str) -> None:
    """
    Save calibration parameters to a file.
    
    Args:
        calibration_params: Dictionary with calibration parameters
        filepath: Path to save the calibration parameters
    """
    np.save(filepath, calibration_params)
    logger.info(f"Saved calibration parameters to {filepath}")

def load_calibration(filepath: str) -> Dict[str, np.ndarray]:
    """
    Load calibration parameters from a file.
    
    Args:
        filepath: Path to the calibration parameters file
    
    Returns:
        Dictionary with calibration parameters
    """
    calibration_params = np.load(filepath, allow_pickle=True).item()
    logger.info(f"Loaded calibration parameters from {filepath}")
    return calibration_params

def estimate_gravity_from_static_period(imu_df: pd.DataFrame, 
                                       window_size: int = 100) -> Tuple[np.ndarray, float]:
    """
    Estimate gravity direction from a static period in the IMU data.
    
    Args:
        imu_df: DataFrame with IMU data
        window_size: Size of the window to use for detecting static periods
    
    Returns:
        Tuple of (gravity_direction, confidence)
    """
    # This is a simpler version of the gravity estimation from imu_parser.py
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