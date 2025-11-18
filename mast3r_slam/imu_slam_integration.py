"""
IMU-SLAM Integration Module

This module bridges the gap between IMU data processing and the SLAM system.
It loads IMU data, processes it through the calibration pipeline, generates
pose estimates, and feeds them into the pose prior interface.
"""

import torch
import numpy as np
import lietorch
from typing import Optional, Dict, List, Tuple
from pathlib import Path
import logging

from .pose_prior_interface import PosePriorInterface, PosePrior

# Import IMU fusion modules
try:
    from imu_fusion import (
        parse_imu_log,
        synchronize_imu_to_frames,
        load_calibration,
        apply_calibration,
        convert_to_camera_frame,
        IMUCameraExtrinsics
    )
    from imu_fusion.preintegration import preintegrate_imu
    HAS_IMU_FUSION = True
except ImportError:
    HAS_IMU_FUSION = False
    logging.warning("IMU fusion modules not available. IMU integration disabled.")

logger = logging.getLogger(__name__)


class IMUSLAMIntegrator:
    """
    Integrates IMU data with the SLAM system by generating pose priors from IMU measurements.
    
    This class handles:
    - Loading and parsing IMU data
    - Applying calibration and extrinsics
    - Synchronizing IMU data with camera frames
    - Generating pose estimates from IMU preintegration
    - Feeding pose priors into the SLAM system
    """
    
    def __init__(self, 
                 device: str = "cuda",
                 imu_file: Optional[str] = None,
                 calibration_file: Optional[str] = None,
                 extrinsics_file: Optional[str] = None):
        """
        Initialize the IMU-SLAM integrator.
        
        Args:
            device: Device to use for tensor operations
            imu_file: Path to IMU data file (CSV format)
            calibration_file: Path to IMU calibration file (.npy)
            extrinsics_file: Path to IMU-camera extrinsics file (.npz)
        """
        self.device = device
        self.imu_file = imu_file
        self.calibration_file = calibration_file
        self.extrinsics_file = extrinsics_file
        
        # IMU data storage
        self.imu_df = None
        self.calibrated_imu_df = None
        self.camera_frame_imu_df = None
        self.frame_timestamps = []
        
        # Calibration data
        self.imu_calibration = None
        self.extrinsics = None
        
        # Current pose state for IMU integration
        self.current_pose = None  # lietorch.Sim3
        self.current_velocity = None  # [3] tensor
        self.current_timestamp = None
        
        # Preintegration cache
        self.preintegration_cache = {}  # (frame_i, frame_j) -> PreintegratedIMU
        
        # Statistics
        self.num_pose_priors_added = 0
        self.num_frames_processed = 0
        
        if not HAS_IMU_FUSION:
            logger.warning("IMU fusion modules not available. Integration will be limited.")
            return
        
        # Load IMU data if provided
        if imu_file and Path(imu_file).exists():
            self.load_imu_data(imu_file)
        
        # Load calibration if provided
        if calibration_file and Path(calibration_file).exists():
            self.load_calibration(calibration_file)
        
        # Load extrinsics if provided
        if extrinsics_file and Path(extrinsics_file).exists():
            self.load_extrinsics(extrinsics_file)
        
        logger.info(f"Initialized IMUSLAMIntegrator on device: {device}")
    
    def load_imu_data(self, imu_file: str) -> bool:
        """
        Load IMU data from a CSV file.
        
        Args:
            imu_file: Path to IMU data file
            
        Returns:
            True if successful, False otherwise
        """
        try:
            self.imu_df = parse_imu_log(imu_file)
            if self.imu_df is None or len(self.imu_df) == 0:
                logger.error(f"Failed to parse IMU data from {imu_file}")
                return False
            
            logger.info(f"Loaded {len(self.imu_df)} IMU measurements from {imu_file}")
            
            # Apply calibration if available
            if self.imu_calibration is not None:
                self.apply_imu_calibration()
            
            # Convert to camera frame if extrinsics available
            if self.extrinsics is not None:
                self.convert_to_camera_frame()
            
            return True
        except Exception as e:
            logger.error(f"Error loading IMU data: {e}")
            return False
    
    def load_calibration(self, calibration_file: str) -> bool:
        """
        Load IMU calibration parameters.
        
        Args:
            calibration_file: Path to calibration file (.npy)
            
        Returns:
            True if successful, False otherwise
        """
        try:
            self.imu_calibration = load_calibration(calibration_file)
            logger.info(f"Loaded IMU calibration from {calibration_file}")
            
            # Apply calibration to loaded IMU data if available
            if self.imu_df is not None:
                self.apply_imu_calibration()
            
            return True
        except Exception as e:
            logger.error(f"Error loading calibration: {e}")
            return False
    
    def load_extrinsics(self, extrinsics_file: str) -> bool:
        """
        Load IMU-camera extrinsics.
        
        Args:
            extrinsics_file: Path to extrinsics file (.npz)
            
        Returns:
            True if successful, False otherwise
        """
        try:
            extrinsics_data = np.load(extrinsics_file)
            self.extrinsics = IMUCameraExtrinsics(
                rotation=extrinsics_data.get('rotation', np.eye(3)),
                translation=extrinsics_data.get('translation', np.zeros(3))
            )
            logger.info(f"Loaded extrinsics from {extrinsics_file}")
            
            # Convert to camera frame if IMU data is loaded
            if self.imu_df is not None:
                self.convert_to_camera_frame()
            
            return True
        except Exception as e:
            logger.error(f"Error loading extrinsics: {e}")
            return False
    
    def apply_imu_calibration(self) -> None:
        """Apply IMU calibration to the loaded IMU data."""
        if self.imu_df is None or self.imu_calibration is None:
            return
        
        try:
            self.calibrated_imu_df = apply_calibration(self.imu_df, self.imu_calibration)
            logger.info("Applied IMU calibration")
        except Exception as e:
            logger.error(f"Error applying calibration: {e}")
            self.calibrated_imu_df = self.imu_df
    
    def convert_to_camera_frame(self) -> None:
        """Convert IMU data to camera frame using extrinsics."""
        if self.extrinsics is None:
            return
        
        imu_df_to_convert = self.calibrated_imu_df if self.calibrated_imu_df is not None else self.imu_df
        if imu_df_to_convert is None:
            return
        
        try:
            self.camera_frame_imu_df = convert_to_camera_frame(imu_df_to_convert, self.extrinsics)
            logger.info("Converted IMU data to camera frame")
        except Exception as e:
            logger.error(f"Error converting to camera frame: {e}")
            self.camera_frame_imu_df = imu_df_to_convert
    
    def set_frame_timestamps(self, timestamps: List[float]) -> None:
        """
        Set camera frame timestamps for synchronization.
        
        Args:
            timestamps: List of frame timestamps
        """
        self.frame_timestamps = timestamps
        logger.info(f"Set {len(timestamps)} frame timestamps")
    
    def initialize_pose(self, initial_pose: torch.Tensor, timestamp: float) -> None:
        """
        Initialize the pose state for IMU integration.
        
        Args:
            initial_pose: Initial pose as lietorch.Sim3 tensor
            timestamp: Initial timestamp
        """
        self.current_pose = initial_pose.clone()
        self.current_velocity = torch.zeros(3, device=self.device)
        self.current_timestamp = timestamp
        logger.info(f"Initialized pose at timestamp {timestamp}")
    
    def generate_pose_prior_for_frame(self, 
                                      frame_idx: int,
                                      frame_timestamp: float,
                                      pose_prior_interface: PosePriorInterface) -> Optional[PosePrior]:
        """
        Generate a pose prior for a specific frame using IMU data.
        
        Args:
            frame_idx: Index of the current frame
            frame_timestamp: Timestamp of the current frame
            pose_prior_interface: PosePriorInterface to add the prior to
            
        Returns:
            PosePrior if successful, None otherwise
        """
        if not HAS_IMU_FUSION or self.camera_frame_imu_df is None:
            return None
        
        if self.current_pose is None:
            # First frame - initialize with identity
            initial_pose = lietorch.Sim3.Identity(1, device=self.device)
            self.initialize_pose(initial_pose, frame_timestamp)
            return None
        
        if frame_idx == 0:
            return None
        
        # Get IMU data between previous and current frame
        prev_timestamp = self.frame_timestamps[frame_idx - 1] if frame_idx > 0 else self.current_timestamp
        
        try:
            # Preintegrate IMU between frames
            preintegrated = preintegrate_imu(
                self.camera_frame_imu_df,
                prev_timestamp,
                frame_timestamp
            )
            
            if preintegrated is None:
                return None
            
            # Convert preintegrated motion to pose update
            # delta_rotation is quaternion [w, x, y, z]
            # delta_position is translation [x, y, z]
            
            # Convert quaternion to rotation matrix
            q = preintegrated.delta_rotation  # [w, x, y, z]
            R = self._quaternion_to_rotation_matrix(q)
            
            # Get translation
            t = preintegrated.delta_position
            
            # Create relative pose transformation
            delta_pose = lietorch.Sim3.Identity(1, device=self.device)
            delta_pose.rotation_ = torch.from_numpy(R).float().to(self.device).unsqueeze(0)
            delta_pose.translation_ = torch.from_numpy(t).float().to(self.device).unsqueeze(0)
            
            # Apply to current pose
            new_pose = self.current_pose * delta_pose
            
            # Estimate uncertainty from covariance
            # Use diagonal of covariance matrix as uncertainty
            covariance = preintegrated.covariance
            uncertainty = torch.from_numpy(covariance[:6, :6]).float().to(self.device)
            
            # Create pose prior
            pose_prior = PosePrior(
                pose=new_pose,
                uncertainty=uncertainty,
                timestamp=frame_timestamp,
                source="imu",
                weight=0.3  # Default weight, can be configured
            )
            
            # Add to pose prior interface
            pose_prior_interface.add_imu_pose_prior(
                new_pose,
                frame_timestamp,
                uncertainty,
                weight=0.3
            )
            
            # Update current state
            self.current_pose = new_pose.clone()
            self.current_timestamp = frame_timestamp
            
            self.num_pose_priors_added += 1
            self.num_frames_processed += 1
            
            if self.num_frames_processed % 30 == 0:
                logger.debug(f"Generated {self.num_pose_priors_added} pose priors for {self.num_frames_processed} frames")
            
            return pose_prior
            
        except Exception as e:
            logger.error(f"Error generating pose prior for frame {frame_idx}: {e}")
            return None
    
    def _quaternion_to_rotation_matrix(self, q: np.ndarray) -> np.ndarray:
        """
        Convert quaternion [w, x, y, z] to rotation matrix.
        
        Args:
            q: Quaternion [w, x, y, z]
            
        Returns:
            3x3 rotation matrix
        """
        w, x, y, z = q
        
        R = np.array([
            [1 - 2*(y**2 + z**2), 2*(x*y - w*z), 2*(x*z + w*y)],
            [2*(x*y + w*z), 1 - 2*(x**2 + z**2), 2*(y*z - w*x)],
            [2*(x*z - w*y), 2*(y*z + w*x), 1 - 2*(x**2 + y**2)]
        ])
        
        return R
    
    def update_pose_from_slam(self, pose: torch.Tensor, timestamp: float) -> None:
        """
        Update the current pose estimate from SLAM (for feedback loop).
        
        Args:
            pose: Updated pose from SLAM
            timestamp: Timestamp of the update
        """
        self.current_pose = pose.clone()
        self.current_timestamp = timestamp
    
    def get_statistics(self) -> Dict[str, any]:
        """
        Get statistics about IMU integration.
        
        Returns:
            Dictionary with statistics
        """
        return {
            "num_pose_priors_added": self.num_pose_priors_added,
            "num_frames_processed": self.num_frames_processed,
            "imu_data_loaded": self.imu_df is not None,
            "calibration_loaded": self.imu_calibration is not None,
            "extrinsics_loaded": self.extrinsics is not None,
            "num_imu_measurements": len(self.imu_df) if self.imu_df is not None else 0
        }

