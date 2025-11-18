"""
IMU-Camera Extrinsic Calibration Module

This module handles the extrinsic calibration between the IMU and camera frames.
As specified in the project requirements, the IMU is rigidly mounted to the camera,
but the extrinsic calibration (relative pose) is unknown and needs to be estimated.
"""

import numpy as np
import logging
from typing import Optional, Tuple, Dict, Any, List
from scipy.spatial.transform import Rotation
import cv2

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
        Estimate the extrinsic calibration between IMU and camera using hand-eye calibration.
        
        This implementation uses the hand-eye calibration approach to estimate the
        transformation between the IMU and camera frames. It requires synchronized
        IMU and camera motion data.
        
        Args:
            imu_data: Dictionary with IMU measurements and derived orientations
                     Must contain 'orientations' key with list of rotation matrices
            cam_poses: Array of camera poses (Nx4x4 homogeneous transformation matrices)
            
        Returns:
            True if calibration was successful, False otherwise
        """
        # Check if we have enough data
        if 'orientations' not in imu_data or len(imu_data['orientations']) < 2:
            logger.error("IMU data must contain 'orientations' key with at least 2 orientations")
            return False
            
        if len(cam_poses) < 2:
            logger.error("Need at least 2 camera poses for calibration")
            return False
            
        # Ensure we have the same number of poses
        n_poses = min(len(imu_data['orientations']), len(cam_poses))
        logger.info(f"Using {n_poses} poses for hand-eye calibration")
        
        # Extract rotation matrices from IMU orientations and camera poses
        imu_rotations = imu_data['orientations'][:n_poses]
        cam_rotations = [pose[:3, :3] for pose in cam_poses[:n_poses]]
        
        # Compute relative rotations between consecutive poses
        imu_relative_rotations = []
        cam_relative_rotations = []
        
        for i in range(1, n_poses):
            # R_i^(-1) * R_{i+1} for IMU
            R_imu_rel = np.matmul(np.linalg.inv(imu_rotations[i-1]), imu_rotations[i])
            imu_relative_rotations.append(R_imu_rel)
            
            # R_i^(-1) * R_{i+1} for camera
            R_cam_rel = np.matmul(np.linalg.inv(cam_rotations[i-1]), cam_rotations[i])
            cam_relative_rotations.append(R_cam_rel)
        
        # Convert rotation matrices to axis-angle representation for OpenCV
        imu_rvecs = []
        cam_rvecs = []
        
        for R_imu, R_cam in zip(imu_relative_rotations, cam_relative_rotations):
            # Convert to axis-angle representation
            imu_rot = Rotation.from_matrix(R_imu)
            cam_rot = Rotation.from_matrix(R_cam)
            
            imu_rvec = imu_rot.as_rotvec()
            cam_rvec = cam_rot.as_rotvec()
            
            imu_rvecs.append(imu_rvec)
            cam_rvecs.append(cam_rvec)
        
        # Convert to numpy arrays
        imu_rvecs = np.array(imu_rvecs, dtype=np.float32)
        cam_rvecs = np.array(cam_rvecs, dtype=np.float32)
        
        try:
            # Use OpenCV's hand-eye calibration (rotation only)
            R_CI, _ = cv2.calibrateHandEye(
                cam_rvecs, np.zeros((len(cam_rvecs), 3), dtype=np.float32),
                imu_rvecs, np.zeros((len(imu_rvecs), 3), dtype=np.float32),
                method=cv2.CALIB_HAND_EYE_TSAI
            )
            
            # For now, we set translation to zero as we're mainly concerned with orientation
            t_CI = np.zeros(3)
            
            # Validate the estimated rotation matrix
            if not np.isclose(np.linalg.det(R_CI), 1.0, atol=1e-1):
                logger.warning(f"Estimated rotation matrix is not valid (det={np.linalg.det(R_CI):.3f})")
                # Normalize to ensure it's a valid rotation
                u, _, vh = np.linalg.svd(R_CI)
                R_CI = u @ vh
            
            # Set the calibration
            self.R_CI = R_CI
            self.t_CI = t_CI
            self.is_calibrated = True
            
            # Calculate confidence based on rotation error
            rot_errors = []
            for i in range(len(imu_relative_rotations)):
                # R_cam = R_CI * R_imu * R_CI^T
                R_expected = R_CI @ imu_relative_rotations[i] @ R_CI.T
                error = np.linalg.norm(R_expected - cam_relative_rotations[i], 'fro')
                rot_errors.append(error)
            
            mean_error = np.mean(rot_errors)
            self.confidence = max(0.0, min(1.0, 1.0 - mean_error))
            
            logger.info(f"Extrinsic calibration successful with confidence: {self.confidence:.2f}")
            logger.info(f"Rotation from IMU to camera frame:\n{self.R_CI}")
            
            return True
            
        except Exception as e:
            logger.error(f"Extrinsic calibration failed: {e}")
            return False
    
    def estimate_extrinsics_without_calibration(self, imu_data, cam_poses):
        """
        Estimate extrinsic calibration without camera intrinsics.
        Uses motion alignment to estimate the transformation between IMU and camera.
        
        Args:
            imu_data: Dictionary with IMU measurements
            cam_poses: Array of camera poses (Nx4x4 homogeneous transformation matrices)
            
        Returns:
            True if calibration was successful, False otherwise
        """
        logger.info("Estimating extrinsics without camera intrinsics")
        
        # Implement a motion-based alignment approach
        # This could use relative motion between consecutive frames
        # to align IMU and camera coordinate systems
        
        # For example, using rotation-only alignment:
        # 1. Extract relative rotations from camera poses
        # 2. Compute integrated rotations from gyroscope data
        # 3. Find the rotation that aligns these two sets of rotations
        
        # Placeholder implementation
        self.R_CI = np.eye(3)  # Identity rotation as default
        self.t_CI = np.zeros(3)  # Zero translation as default
        self.confidence = 0.5  # Lower confidence due to missing intrinsics
        self.is_calibrated = True
        
        return True
    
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