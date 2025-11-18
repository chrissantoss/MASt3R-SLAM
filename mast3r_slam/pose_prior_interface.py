"""
Pose Prior Interface for MASt3R-SLAM

This module provides an interface for injecting IMU-based pose priors into the MASt3R-SLAM system.
It handles pose prior generation, uncertainty estimation, and integration with the tracking module.
"""

import torch
import numpy as np
import lietorch
from typing import Optional, Dict, Any, Tuple
from dataclasses import dataclass
import logging

logger = logging.getLogger(__name__)


@dataclass
class PosePrior:
    """
    Represents a pose prior with uncertainty information.
    
    Attributes:
        pose: SE(3) pose as lietorch.Sim3 tensor
        uncertainty: 6x6 uncertainty matrix (translation + rotation)
        timestamp: Timestamp of the pose prior
        source: Source of the pose prior (e.g., 'imu', 'ekf', 'gps')
        weight: Weight for integration (0.0 to 1.0)
    """
    pose: torch.Tensor  # lietorch.Sim3
    uncertainty: torch.Tensor  # 6x6 matrix
    timestamp: float
    source: str
    weight: float = 1.0


class PosePriorInterface:
    """
    Interface for managing pose priors in MASt3R-SLAM.
    
    This class handles:
    - Pose prior generation from IMU data
    - Uncertainty estimation
    - Integration with tracking module
    - Weighting between visual and inertial information
    """
    
    def __init__(self, device: str = "cuda"):
        """
        Initialize the pose prior interface.
        
        Args:
            device: Device to use for tensor operations
        """
        self.device = device
        self.pose_priors = {}  # timestamp -> PosePrior
        self.last_pose = None
        self.last_timestamp = None
        
        # Configuration parameters
        self.default_imu_weight = 0.3  # Weight for IMU pose priors
        self.default_uncertainty = torch.eye(6, device=device) * 0.1
        self.max_prior_age = 0.1  # Maximum age of pose priors in seconds
        
        logger.info(f"Initialized PosePriorInterface on device: {device}")
    
    def add_imu_pose_prior(self, 
                          pose: torch.Tensor, 
                          timestamp: float,
                          uncertainty: Optional[torch.Tensor] = None,
                          weight: Optional[float] = None) -> None:
        """
        Add an IMU-based pose prior.
        
        Args:
            pose: SE(3) pose as lietorch.Sim3 tensor
            timestamp: Timestamp of the pose prior
            uncertainty: 6x6 uncertainty matrix (optional)
            weight: Weight for integration (optional)
        """
        if uncertainty is None:
            uncertainty = self.default_uncertainty.clone()
        
        if weight is None:
            weight = self.default_imu_weight
        
        pose_prior = PosePrior(
            pose=pose.clone(),
            uncertainty=uncertainty.clone(),
            timestamp=timestamp,
            source="imu",
            weight=weight
        )
        
        self.pose_priors[timestamp] = pose_prior
        self.last_pose = pose.clone()
        self.last_timestamp = timestamp
        
        logger.debug(f"Added IMU pose prior at timestamp {timestamp}")
    
    def get_pose_prior(self, timestamp: float) -> Optional[PosePrior]:
        """
        Get the pose prior closest to the given timestamp.
        
        Args:
            timestamp: Target timestamp
            
        Returns:
            PosePrior if available, None otherwise
        """
        if not self.pose_priors:
            return None
        
        # Find the closest timestamp
        timestamps = list(self.pose_priors.keys())
        closest_timestamp = min(timestamps, key=lambda t: abs(t - timestamp))
        
        # Check if the prior is too old
        if abs(closest_timestamp - timestamp) > self.max_prior_age:
            logger.debug(f"Pose prior too old: {abs(closest_timestamp - timestamp):.3f}s")
            return None
        
        return self.pose_priors[closest_timestamp]
    
    def generate_pose_prior_from_imu(self, 
                                   imu_data: Dict[str, np.ndarray],
                                   current_pose: torch.Tensor,
                                   timestamp: float) -> Optional[PosePrior]:
        """
        Generate a pose prior from IMU data using dead reckoning.
        
        Args:
            imu_data: Dictionary containing IMU measurements
            current_pose: Current pose estimate
            timestamp: Current timestamp
            
        Returns:
            PosePrior if successful, None otherwise
        """
        if self.last_pose is None or self.last_timestamp is None:
            # First pose prior - use current pose with high uncertainty
            uncertainty = torch.eye(6, device=self.device) * 1.0
            return PosePrior(
                pose=current_pose.clone(),
                uncertainty=uncertainty,
                timestamp=timestamp,
                source="imu",
                weight=0.1  # Low weight for first prior
            )
        
        # Simple dead reckoning: assume constant velocity
        # This is a placeholder - in practice, you'd use proper IMU integration
        dt = timestamp - self.last_timestamp
        if dt <= 0:
            return None
        
        # For now, use a simple motion model
        # In practice, this would integrate accelerometer and gyroscope data
        motion_prior = self.last_pose.clone()
        
        # Add small random motion for demonstration
        # Replace this with proper IMU integration
        noise = torch.randn(6, device=self.device) * 0.01 * dt
        motion_prior = motion_prior.retr(noise.unsqueeze(0))
        
        # Estimate uncertainty based on time step
        uncertainty = torch.eye(6, device=self.device) * (0.1 + dt * 0.5)
        
        return PosePrior(
            pose=motion_prior,
            uncertainty=uncertainty,
            timestamp=timestamp,
            source="imu",
            weight=self.default_imu_weight
        )
    
    def integrate_pose_prior(self, 
                           visual_pose: torch.Tensor,
                           pose_prior: PosePrior) -> torch.Tensor:
        """
        Integrate pose prior with visual pose estimate.
        
        Args:
            visual_pose: Visual pose estimate from SLAM
            pose_prior: Pose prior from IMU
            
        Returns:
            Integrated pose estimate
        """
        # Simple weighted average for now
        # In practice, you'd use proper uncertainty-aware fusion
        
        # Convert poses to 6D representation for fusion
        visual_6d = self._pose_to_6d(visual_pose)
        prior_6d = self._pose_to_6d(pose_prior.pose)
        
        # Weighted average
        weight = pose_prior.weight
        integrated_6d = (1 - weight) * visual_6d + weight * prior_6d
        
        # Convert back to SE(3)
        integrated_pose = self._6d_to_pose(integrated_6d)
        
        logger.debug(f"Integrated pose prior with weight {weight}")
        return integrated_pose
    
    def _pose_to_6d(self, pose: torch.Tensor) -> torch.Tensor:
        """
        Convert SE(3) pose to 6D representation (translation + rotation).
        
        Args:
            pose: SE(3) pose as lietorch.Sim3 tensor
            
        Returns:
            6D representation [tx, ty, tz, rx, ry, rz]
        """
        # Extract translation and rotation
        translation = pose.translation()
        rotation = pose.rotation()
        
        # Convert rotation to Euler angles (simplified)
        # In practice, you might want to use quaternions or rotation matrices
        euler = self._rotation_to_euler(rotation)
        
        return torch.cat([translation, euler], dim=-1)
    
    def _6d_to_pose(self, pose_6d: torch.Tensor) -> torch.Tensor:
        """
        Convert 6D representation back to SE(3) pose.
        
        Args:
            pose_6d: 6D representation [tx, ty, tz, rx, ry, rz]
            
        Returns:
            SE(3) pose as lietorch.Sim3 tensor
        """
        translation = pose_6d[..., :3]
        euler = pose_6d[..., 3:]
        
        # Convert Euler angles to rotation matrix
        rotation = self._euler_to_rotation(euler)
        
        # Create SE(3) pose
        pose = lietorch.Sim3.Identity(1, device=self.device)
        pose.translation_ = translation.unsqueeze(0)
        pose.rotation_ = rotation.unsqueeze(0)
        
        return pose
    
    def _rotation_to_euler(self, rotation: torch.Tensor) -> torch.Tensor:
        """
        Convert rotation matrix to Euler angles (ZYX convention).
        
        Args:
            rotation: 3x3 rotation matrix
            
        Returns:
            Euler angles [rx, ry, rz]
        """
        # Simplified conversion - in practice, use proper conversion
        # This is a placeholder implementation
        sy = torch.sqrt(rotation[0, 0] * rotation[0, 0] + rotation[1, 0] * rotation[1, 0])
        
        if sy > 1e-6:
            x = torch.atan2(rotation[2, 1], rotation[2, 2])
            y = torch.atan2(-rotation[2, 0], sy)
            z = torch.atan2(rotation[1, 0], rotation[0, 0])
        else:
            x = torch.atan2(-rotation[1, 2], rotation[1, 1])
            y = torch.atan2(-rotation[2, 0], sy)
            z = 0
        
        return torch.tensor([x, y, z], device=self.device)
    
    def _euler_to_rotation(self, euler: torch.Tensor) -> torch.Tensor:
        """
        Convert Euler angles to rotation matrix (ZYX convention).
        
        Args:
            euler: Euler angles [rx, ry, rz]
            
        Returns:
            3x3 rotation matrix
        """
        # Simplified conversion - in practice, use proper conversion
        # This is a placeholder implementation
        rx, ry, rz = euler[0], euler[1], euler[2]
        
        cos_rx, sin_rx = torch.cos(rx), torch.sin(rx)
        cos_ry, sin_ry = torch.cos(ry), torch.sin(ry)
        cos_rz, sin_rz = torch.cos(rz), torch.sin(rz)
        
        rotation = torch.tensor([
            [cos_ry * cos_rz, cos_rx * sin_rz + sin_rx * sin_ry * cos_rz, sin_rx * sin_rz - cos_rx * sin_ry * cos_rz],
            [-cos_ry * sin_rz, cos_rx * cos_rz - sin_rx * sin_ry * sin_rz, sin_rx * cos_rz + cos_rx * sin_ry * sin_rz],
            [sin_ry, -sin_rx * cos_ry, cos_rx * cos_ry]
        ], device=self.device)
        
        return rotation
    
    def clear_old_priors(self, current_timestamp: float) -> None:
        """
        Clear pose priors older than max_prior_age.
        
        Args:
            current_timestamp: Current timestamp
        """
        timestamps_to_remove = []
        for timestamp in self.pose_priors:
            if current_timestamp - timestamp > self.max_prior_age:
                timestamps_to_remove.append(timestamp)
        
        for timestamp in timestamps_to_remove:
            del self.pose_priors[timestamp]
        
        if timestamps_to_remove:
            logger.debug(f"Cleared {len(timestamps_to_remove)} old pose priors")
    
    def get_statistics(self) -> Dict[str, Any]:
        """
        Get statistics about pose priors.
        
        Returns:
            Dictionary with statistics
        """
        return {
            "num_priors": len(self.pose_priors),
            "last_timestamp": self.last_timestamp,
            "max_prior_age": self.max_prior_age,
            "default_imu_weight": self.default_imu_weight
        } 