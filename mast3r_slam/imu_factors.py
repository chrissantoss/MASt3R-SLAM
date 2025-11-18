"""
IMU Factors for MASt3R-SLAM

This module provides IMU preintegration factors for the factor graph optimization.
It handles IMU bias estimation and preintegration between keyframes.
"""

import torch
import numpy as np
from typing import Dict, List, Optional, Tuple
import logging

logger = logging.getLogger(__name__)


class IMUBias:
    """
    Represents IMU bias parameters.
    
    Attributes:
        accel_bias: Accelerometer bias [3]
        gyro_bias: Gyroscope bias [3]
    """
    
    def __init__(self, device: str = "cuda"):
        self.device = device
        self.accel_bias = torch.zeros(3, device=device)
        self.gyro_bias = torch.zeros(3, device=device)
        
    def get_bias_vector(self) -> torch.Tensor:
        """Get bias as a 6D vector [accel_bias, gyro_bias]."""
        return torch.cat([self.accel_bias, self.gyro_bias])
    
    def set_bias_vector(self, bias_vector: torch.Tensor) -> None:
        """Set bias from a 6D vector [accel_bias, gyro_bias]."""
        assert bias_vector.shape[0] == 6, "Bias vector must be 6D"
        self.accel_bias = bias_vector[:3]
        self.gyro_bias = bias_vector[3:]


class IMUPreintegration:
    """
    IMU preintegration between two keyframes.
    
    This class handles the preintegration of IMU measurements between
    consecutive keyframes to create motion constraints.
    """
    
    def __init__(self, device: str = "cuda"):
        self.device = device
        
        # Preintegration state
        self.delta_R = torch.eye(3, device=device)  # Relative rotation
        self.delta_v = torch.zeros(3, device=device)  # Relative velocity
        self.delta_p = torch.zeros(3, device=device)  # Relative position
        
        # Jacobians for bias correction
        self.dR_dbg = torch.zeros(3, 3, device=device)  # dR/dgyro_bias
        self.dv_dbg = torch.zeros(3, 3, device=device)  # dv/dgyro_bias
        self.dv_dba = torch.zeros(3, 3, device=device)  # dv/daccel_bias
        self.dp_dbg = torch.zeros(3, 3, device=device)  # dp/dgyro_bias
        self.dp_dba = torch.zeros(3, 3, device=device)  # dp/daccel_bias
        
        # Covariance matrix
        self.covariance = torch.eye(9, device=device) * 0.01
        
        # Measurement count
        self.num_measurements = 0
        
        logger.debug("Initialized IMU preintegration")
    
    def reset(self) -> None:
        """Reset preintegration state."""
        self.delta_R = torch.eye(3, device=self.device)
        self.delta_v = torch.zeros(3, device=self.device)
        self.delta_p = torch.zeros(3, device=self.device)
        
        self.dR_dbg = torch.zeros(3, 3, device=self.device)
        self.dv_dbg = torch.zeros(3, 3, device=self.device)
        self.dv_dba = torch.zeros(3, 3, device=self.device)
        self.dp_dbg = torch.zeros(3, 3, device=self.device)
        self.dp_dba = torch.zeros(3, 3, device=self.device)
        
        self.covariance = torch.eye(9, device=self.device) * 0.01
        self.num_measurements = 0
    
    def integrate_measurement(self, 
                            accel: torch.Tensor,
                            gyro: torch.Tensor,
                            dt: float,
                            accel_bias: Optional[torch.Tensor] = None,
                            gyro_bias: Optional[torch.Tensor] = None) -> None:
        """
        Integrate a single IMU measurement.
        
        Args:
            accel: Accelerometer measurement [3]
            gyro: Gyroscope measurement [3]
            dt: Time step
            accel_bias: Accelerometer bias (optional)
            gyro_bias: Gyroscope bias (optional)
        """
        if accel_bias is None:
            accel_bias = torch.zeros(3, device=self.device)
        if gyro_bias is None:
            gyro_bias = torch.zeros(3, device=self.device)
        
        # Correct measurements with bias
        accel_corrected = accel - accel_bias
        gyro_corrected = gyro - gyro_bias
        
        # Simple Euler integration (in practice, use more sophisticated methods)
        # Rotation integration
        angle = gyro_corrected * dt
        angle_norm = torch.norm(angle)
        if angle_norm > 1e-6:
            axis = angle / angle_norm
            dR = self._axis_angle_to_rotation(axis, angle_norm)
        else:
            dR = torch.eye(3, device=self.device)
        
        self.delta_R = self.delta_R @ dR
        
        # Velocity integration
        self.delta_v += accel_corrected * dt
        
        # Position integration
        self.delta_p += self.delta_v * dt
        
        # Update Jacobians (simplified)
        # In practice, these would be computed using the analytical derivatives
        self._update_jacobians(dt, accel_corrected, gyro_corrected)
        
        # Update covariance (simplified)
        self._update_covariance(dt)
        
        self.num_measurements += 1
    
    def _axis_angle_to_rotation(self, axis: torch.Tensor, angle: float) -> torch.Tensor:
        """Convert axis-angle to rotation matrix (Rodrigues formula)."""
        # Simplified implementation
        K = torch.tensor([
            [0, -axis[2], axis[1]],
            [axis[2], 0, -axis[0]],
            [-axis[1], axis[0], 0]
        ], device=self.device)
        
        R = torch.eye(3, device=self.device) + torch.sin(angle) * K + (1 - torch.cos(angle)) * (K @ K)
        return R
    
    def _update_jacobians(self, dt: float, accel: torch.Tensor, gyro: torch.Tensor) -> None:
        """Update Jacobians for bias correction (simplified)."""
        # Simplified Jacobian updates
        # In practice, these would be computed using analytical derivatives
        
        # dR/dgyro_bias
        self.dR_dbg += torch.eye(3, device=self.device) * dt
        
        # dv/dgyro_bias and dv/daccel_bias
        self.dv_dbg += torch.eye(3, device=self.device) * dt
        self.dv_dba += torch.eye(3, device=self.device) * dt
        
        # dp/dgyro_bias and dp/daccel_bias
        self.dp_dbg += torch.eye(3, device=self.device) * dt * dt
        self.dp_dba += torch.eye(3, device=self.device) * dt * dt
    
    def _update_covariance(self, dt: float) -> None:
        """Update covariance matrix (simplified)."""
        # Simplified covariance update
        # In practice, this would use proper noise models
        noise_scale = 0.01 * dt
        self.covariance += torch.eye(9, device=self.device) * noise_scale
    
    def get_preintegrated_measurement(self) -> Dict[str, torch.Tensor]:
        """Get the preintegrated measurement."""
        return {
            'delta_R': self.delta_R,
            'delta_v': self.delta_v,
            'delta_p': self.delta_p,
            'dR_dbg': self.dR_dbg,
            'dv_dbg': self.dv_dbg,
            'dv_dba': self.dv_dba,
            'dp_dbg': self.dp_dbg,
            'dp_dba': self.dp_dba,
            'covariance': self.covariance,
            'num_measurements': self.num_measurements
        }


class IMUFactorGraph:
    """
    Extension of the factor graph to include IMU factors.
    
    This class adds IMU preintegration factors to the existing visual factors
    in the MASt3R-SLAM system.
    """
    
    def __init__(self, device: str = "cuda"):
        self.device = device
        
        # IMU bias parameters
        self.imu_bias = IMUBias(device=device)
        
        # Preintegration objects for each keyframe pair
        self.preintegrations = {}  # (i, j) -> IMUPreintegration
        
        # IMU measurements between keyframes
        self.imu_measurements = {}  # (i, j) -> List[Dict]
        
        # Configuration
        self.use_imu_factors = True
        self.imu_weight = 1.0
        
        logger.info(f"Initialized IMU factor graph on device: {device}")
    
    def add_imu_measurement(self, 
                          keyframe_i: int,
                          keyframe_j: int,
                          accel: torch.Tensor,
                          gyro: torch.Tensor,
                          timestamp: float) -> None:
        """
        Add IMU measurement between two keyframes.
        
        Args:
            keyframe_i: Index of first keyframe
            keyframe_j: Index of second keyframe
            accel: Accelerometer measurement
            gyro: Gyroscope measurement
            timestamp: Measurement timestamp
        """
        key = (keyframe_i, keyframe_j)
        
        if key not in self.imu_measurements:
            self.imu_measurements[key] = []
        
        self.imu_measurements[key].append({
            'accel': accel.clone(),
            'gyro': gyro.clone(),
            'timestamp': timestamp
        })
        
        logger.debug(f"Added IMU measurement for keyframes {keyframe_i} -> {keyframe_j}")
    
    def compute_preintegration(self, keyframe_i: int, keyframe_j: int) -> Optional[IMUPreintegration]:
        """
        Compute preintegration between two keyframes.
        
        Args:
            keyframe_i: Index of first keyframe
            keyframe_j: Index of second keyframe
            
        Returns:
            IMUPreintegration object if measurements exist, None otherwise
        """
        key = (keyframe_i, keyframe_j)
        
        if key not in self.imu_measurements:
            return None
        
        measurements = self.imu_measurements[key]
        if len(measurements) < 2:
            return None
        
        # Sort measurements by timestamp
        measurements.sort(key=lambda x: x['timestamp'])
        
        # Create preintegration object
        preintegration = IMUPreintegration(device=self.device)
        
        # Integrate measurements
        for i in range(len(measurements) - 1):
            m1 = measurements[i]
            m2 = measurements[i + 1]
            
            dt = m2['timestamp'] - m1['timestamp']
            if dt <= 0:
                continue
            
            # Use average of consecutive measurements
            accel = (m1['accel'] + m2['accel']) / 2
            gyro = (m1['gyro'] + m2['gyro']) / 2
            
            preintegration.integrate_measurement(
                accel, gyro, dt,
                self.imu_bias.accel_bias,
                self.imu_bias.gyro_bias
            )
        
        self.preintegrations[key] = preintegration
        return preintegration
    
    def add_imu_factor(self, 
                      keyframe_i: int,
                      keyframe_j: int,
                      pose_i: torch.Tensor,
                      pose_j: torch.Tensor) -> Optional[torch.Tensor]:
        """
        Add IMU factor to the optimization.
        
        Args:
            keyframe_i: Index of first keyframe
            keyframe_j: Index of second keyframe
            pose_i: Pose of first keyframe
            pose_j: Pose of second keyframe
            
        Returns:
            Residual vector if factor was added, None otherwise
        """
        if not self.use_imu_factors:
            return None
        
        preintegration = self.compute_preintegration(keyframe_i, keyframe_j)
        if preintegration is None:
            return None
        
        # Compute predicted measurement from poses
        # This is a simplified implementation
        # In practice, you'd use proper SE(3) operations
        
        # Extract rotation and translation from poses
        R_i = pose_i[:3, :3]
        t_i = pose_i[:3, 3]
        R_j = pose_j[:3, :3]
        t_j = pose_j[:3, 3]
        
        # Compute relative pose
        R_rel = R_i.T @ R_j
        t_rel = R_i.T @ (t_j - t_i)
        
        # Compute residual
        delta_R_meas = preintegration.delta_R
        delta_p_meas = preintegration.delta_p
        
        # Rotation residual (simplified)
        R_residual = R_rel - delta_R_meas
        
        # Translation residual
        t_residual = t_rel - delta_p_meas
        
        # Combine residuals
        residual = torch.cat([
            R_residual.flatten(),
            t_residual
        ])
        
        logger.debug(f"Added IMU factor for keyframes {keyframe_i} -> {keyframe_j}")
        return residual
    
    def update_bias(self, bias_update: torch.Tensor) -> None:
        """
        Update IMU bias parameters.
        
        Args:
            bias_update: Bias update vector [6]
        """
        current_bias = self.imu_bias.get_bias_vector()
        new_bias = current_bias + bias_update
        self.imu_bias.set_bias_vector(new_bias)
        
        # Recompute preintegrations with new bias
        self._recompute_preintegrations()
        
        logger.debug("Updated IMU bias parameters")
    
    def _recompute_preintegrations(self) -> None:
        """Recompute all preintegrations with current bias."""
        for key in self.preintegrations:
            keyframe_i, keyframe_j = key
            self.compute_preintegration(keyframe_i, keyframe_j)
    
    def get_statistics(self) -> Dict[str, any]:
        """Get statistics about IMU factors."""
        return {
            'num_preintegrations': len(self.preintegrations),
            'num_measurements': sum(len(ms) for ms in self.imu_measurements.values()),
            'use_imu_factors': self.use_imu_factors,
            'imu_weight': self.imu_weight,
            'accel_bias': self.imu_bias.accel_bias.cpu().numpy(),
            'gyro_bias': self.imu_bias.gyro_bias.cpu().numpy()
        } 