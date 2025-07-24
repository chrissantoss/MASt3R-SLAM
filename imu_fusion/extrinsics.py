"""
IMU-Camera Extrinsic Calibration Module

This module handles the extrinsic calibration between the IMU and camera frames.
As specified in the project requirements, the IMU is rigidly mounted to the camera,
but the extrinsic calibration (relative pose) is unknown and needs to be estimated.
"""

import numpy as np
import logging
from typing import Optional, Tuple, Dict, Any
from scipy.spatial.transform import Rotation

logger = logging.getLogger(__name__)

class IMUCameraExtrinsics:
    """
    Represents and manages the extrinsic calibration between IMU and camera frames.
    
    In visual-inertial SLAM, the extrinsic calibration refers to the rigid transformation
    between the IMU frame and the camera frame. This includes:
    - Rotation matrix R_CI (rotation from IMU frame to camera frame)
    - Translation vector t_CI (translation from IMU frame to camera frame)
    
    Since the extrinsic calibration is unknown, this class provides methods to:
    1. Initialize with default values (identity rotation, zero translation)
    2. Update the calibration based on estimation algorithms
    3. Transform measurements between the two frames
    """
    
    def __init__(self):
        """
        Initialize the extrinsic calibration with default values.
        By default, we assume the IMU and camera frames are aligned (identity transformation).
        """
        # Rotation from IMU to camera frame (3x3 matrix)
        self.R_CI = np.eye(3)
        
        # Translation from IMU to camera frame (3x1 vector)
        self.t_CI = np.zeros(3)
        
        # Confidence in the calibration (0-1, where 1 is highest confidence)
        self.confidence = 0.0
        
        # Flag indicating if the calibration has been estimated
        self.is_calibrated = False
        
        logger.info("Initialized IMU-camera extrinsics with default values (identity transformation)")
        logger.warning("Extrinsic calibration is unknown and needs to be estimated")
    
    def set_calibration(self, R_CI: np.ndarray, t_CI: np.ndarray, confidence: float = 1.0):
        """
        Set the extrinsic calibration manually.
        
        Args:
            R_CI: 3x3 rotation matrix from IMU to camera frame
            t_CI: 3x1 translation vector from IMU to camera frame
            confidence: Confidence in the calibration (0-1)
        """
        if R_CI.shape != (3, 3) or t_CI.shape != (3,):
            raise ValueError("Invalid dimensions for rotation matrix or translation vector")
        
        # Ensure R is a valid rotation matrix
        if not np.isclose(np.linalg.det(R_CI), 1.0, atol=1e-6):
            logger.warning("Provided rotation matrix is not a valid rotation (det != 1)")
            # Normalize to ensure it's a valid rotation
            u, _, vh = np.linalg.svd(R_CI)
            R_CI = u @ vh
        
        self.R_CI = R_CI
        self.t_CI = t_CI
        self.confidence = confidence
        self.is_calibrated = True
        
        logger.info("Set IMU-camera extrinsic calibration manually")
    
    def transform_imu_to_camera(self, imu_data: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        """
        Transform IMU measurements from the IMU frame to the camera frame.
        
        Args:
            imu_data: Dictionary with keys 'accel' and 'gyro', each containing
                      Nx3 arrays of accelerometer and gyroscope measurements
        
        Returns:
            Dictionary with transformed IMU measurements in the camera frame
        """
        if not self.is_calibrated:
            logger.warning("Using default extrinsic calibration for transformation")
        
        accel_imu = imu_data['accel']
        gyro_imu = imu_data['gyro']
        
        # Transform accelerometer readings
        # a_C = R_CI * a_I + cross(w_I, cross(w_I, t_CI))
        accel_cam = np.zeros_like(accel_imu)
        for i in range(len(accel_imu)):
            accel_cam[i] = self.R_CI @ accel_imu[i]
            # Note: The second term (centripetal acceleration) is omitted for now
            # as it requires the angular velocity and can be added in a more advanced implementation
        
        # Transform gyroscope readings
        # w_C = R_CI * w_I
        gyro_cam = np.zeros_like(gyro_imu)
        for i in range(len(gyro_imu)):
            gyro_cam[i] = self.R_CI @ gyro_imu[i]
        
        return {
            'accel': accel_cam,
            'gyro': gyro_cam,
            'original': imu_data
        }
    
    def transform_camera_to_imu(self, cam_data: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        """
        Transform measurements from the camera frame to the IMU frame.
        
        Args:
            cam_data: Dictionary with keys for camera frame measurements
        
        Returns:
            Dictionary with transformed measurements in the IMU frame
        """
        if not self.is_calibrated:
            logger.warning("Using default extrinsic calibration for transformation")
        
        # Inverse transformation
        R_IC = self.R_CI.T
        t_IC = -R_IC @ self.t_CI
        
        # Transform data based on the type of measurements
        # This is a placeholder for actual implementation
        return {
            'transformed': True,
            'R_IC': R_IC,
            't_IC': t_IC,
            'original': cam_data
        }
    
    def estimate_calibration(self, imu_data: Dict[str, np.ndarray], cam_poses: np.ndarray) -> bool:
        """
        Estimate the extrinsic calibration between IMU and camera.
        
        This is a placeholder for an actual calibration algorithm. In a real implementation,
        this would use methods like hand-eye calibration or online estimation.
        
        Args:
            imu_data: Dictionary with IMU measurements
            cam_poses: Array of camera poses
            
        Returns:
            True if calibration was successful, False otherwise
        """
        logger.warning("Extrinsic calibration estimation is not yet implemented")
        logger.info("Using default calibration (identity transformation)")
        return False
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert the extrinsic calibration to a dictionary for serialization."""
        return {
            'R_CI': self.R_CI.tolist(),
            't_CI': self.t_CI.tolist(),
            'confidence': self.confidence,
            'is_calibrated': self.is_calibrated
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'IMUCameraExtrinsics':
        """Create an extrinsic calibration instance from a dictionary."""
        extrinsics = cls()
        extrinsics.R_CI = np.array(data['R_CI'])
        extrinsics.t_CI = np.array(data['t_CI'])
        extrinsics.confidence = data['confidence']
        extrinsics.is_calibrated = data['is_calibrated']
        return extrinsics
    
    def __str__(self) -> str:
        """String representation of the extrinsic calibration."""
        status = "Calibrated" if self.is_calibrated else "Uncalibrated"
        return f"IMU-Camera Extrinsics ({status}, confidence: {self.confidence:.2f})" 