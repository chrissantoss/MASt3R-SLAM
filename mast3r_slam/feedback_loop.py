"""
Feedback Loop for MASt3R-SLAM

This module implements a feedback loop mechanism that updates the SLAM state
with filtered pose estimates from the sensor fusion pipeline.
"""

import torch
import numpy as np
from typing import Dict, List, Optional, Tuple, Any
import logging
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class FilteredPose:
    """
    Represents a filtered pose estimate with uncertainty.
    
    Attributes:
        pose: SE(3) pose estimate
        uncertainty: 6x6 uncertainty matrix
        timestamp: Timestamp of the pose
        source: Source of the pose (e.g., 'vio', 'ekf', 'gps')
        confidence: Confidence score (0.0 to 1.0)
    """
    pose: torch.Tensor  # SE(3) pose
    uncertainty: torch.Tensor  # 6x6 uncertainty matrix
    timestamp: float
    source: str
    confidence: float = 1.0


class FeedbackLoop:
    """
    Feedback loop mechanism for updating SLAM state with filtered pose estimates.
    
    This class handles:
    - Pose estimate filtering and smoothing
    - State update mechanism
    - Conflict resolution between different pose estimates
    - Consistency maintenance
    """
    
    def __init__(self, device: str = "cuda"):
        self.device = device
        
        # Filtered pose estimates
        self.filtered_poses = {}  # timestamp -> FilteredPose
        
        # Configuration parameters
        self.max_pose_age = 0.5  # Maximum age of pose estimates in seconds
        self.min_confidence = 0.3  # Minimum confidence for pose updates
        self.smoothing_window = 5  # Number of poses for smoothing
        self.conflict_threshold = 0.1  # Threshold for pose conflicts
        
        # State tracking
        self.last_update_timestamp = None
        self.update_count = 0
        
        logger.info(f"Initialized feedback loop on device: {device}")
    
    def add_filtered_pose(self, 
                         pose: torch.Tensor,
                         uncertainty: torch.Tensor,
                         timestamp: float,
                         source: str,
                         confidence: float = 1.0) -> None:
        """
        Add a filtered pose estimate to the feedback loop.
        
        Args:
            pose: SE(3) pose estimate
            uncertainty: 6x6 uncertainty matrix
            timestamp: Timestamp of the pose
            source: Source of the pose estimate
            confidence: Confidence score
        """
        filtered_pose = FilteredPose(
            pose=pose.clone(),
            uncertainty=uncertainty.clone(),
            timestamp=timestamp,
            source=source,
            confidence=confidence
        )
        
        self.filtered_poses[timestamp] = filtered_pose
        logger.debug(f"Added filtered pose from {source} at timestamp {timestamp}")
    
    def get_filtered_pose(self, timestamp: float) -> Optional[FilteredPose]:
        """
        Get the filtered pose closest to the given timestamp.
        
        Args:
            timestamp: Target timestamp
            
        Returns:
            FilteredPose if available, None otherwise
        """
        if not self.filtered_poses:
            return None
        
        # Find the closest timestamp
        timestamps = list(self.filtered_poses.keys())
        closest_timestamp = min(timestamps, key=lambda t: abs(t - timestamp))
        
        # Check if the pose is too old
        if abs(closest_timestamp - timestamp) > self.max_pose_age:
            logger.debug(f"Filtered pose too old: {abs(closest_timestamp - timestamp):.3f}s")
            return None
        
        return self.filtered_poses[closest_timestamp]
    
    def update_slam_state(self, 
                         current_pose: torch.Tensor,
                         timestamp: float,
                         slam_confidence: float = 1.0) -> Optional[torch.Tensor]:
        """
        Update SLAM state with filtered pose estimate.
        
        Args:
            current_pose: Current SLAM pose estimate
            timestamp: Current timestamp
            slam_confidence: Confidence in SLAM pose estimate
            
        Returns:
            Updated pose if feedback was applied, None otherwise
        """
        filtered_pose = self.get_filtered_pose(timestamp)
        if filtered_pose is None:
            return None
        
        # Check confidence threshold
        if filtered_pose.confidence < self.min_confidence:
            logger.debug(f"Filtered pose confidence too low: {filtered_pose.confidence}")
            return None
        
        # Check for pose conflicts
        if self._has_pose_conflict(current_pose, filtered_pose.pose):
            logger.warning(f"Pose conflict detected at timestamp {timestamp}")
            return None
        
        # Apply feedback update
        updated_pose = self._apply_pose_update(current_pose, filtered_pose, slam_confidence)
        
        # Update tracking
        self.last_update_timestamp = timestamp
        self.update_count += 1
        
        logger.info(f"Applied feedback update at timestamp {timestamp}")
        return updated_pose
    
    def _has_pose_conflict(self, pose1: torch.Tensor, pose2: torch.Tensor) -> bool:
        """
        Check if two poses are in conflict.
        
        Args:
            pose1: First pose
            pose2: Second pose
            
        Returns:
            True if poses are in conflict, False otherwise
        """
        # Compute relative pose difference
        relative_pose = torch.inverse(pose1) @ pose2
        
        # Extract translation and rotation differences
        translation_diff = torch.norm(relative_pose[:3, 3])
        rotation_diff = torch.norm(relative_pose[:3, :3] - torch.eye(3, device=self.device))
        
        # Check if differences exceed thresholds
        translation_conflict = translation_diff > self.conflict_threshold
        rotation_conflict = rotation_diff > self.conflict_threshold
        
        return translation_conflict or rotation_conflict
    
    def _apply_pose_update(self, 
                          current_pose: torch.Tensor,
                          filtered_pose: FilteredPose,
                          slam_confidence: float) -> torch.Tensor:
        """
        Apply pose update using weighted fusion.
        
        Args:
            current_pose: Current SLAM pose
            filtered_pose: Filtered pose estimate
            slam_confidence: Confidence in SLAM pose
            
        Returns:
            Updated pose
        """
        # Weighted fusion based on confidence and uncertainty
        slam_weight = slam_confidence
        filtered_weight = filtered_pose.confidence
        
        # Normalize weights
        total_weight = slam_weight + filtered_weight
        slam_weight /= total_weight
        filtered_weight /= total_weight
        
        # Simple weighted average (in practice, use proper SE(3) fusion)
        # This is a simplified implementation
        updated_pose = slam_weight * current_pose + filtered_weight * filtered_pose.pose
        
        logger.debug(f"Applied pose update with weights: SLAM={slam_weight:.3f}, Filtered={filtered_weight:.3f}")
        return updated_pose
    
    def smooth_poses(self, window_size: Optional[int] = None) -> Dict[float, torch.Tensor]:
        """
        Apply temporal smoothing to pose estimates.
        
        Args:
            window_size: Size of smoothing window (optional)
            
        Returns:
            Dictionary of smoothed poses
        """
        if window_size is None:
            window_size = self.smoothing_window
        
        if len(self.filtered_poses) < window_size:
            return {}
        
        smoothed_poses = {}
        timestamps = sorted(self.filtered_poses.keys())
        
        for i in range(window_size - 1, len(timestamps)):
            # Get poses in window
            window_timestamps = timestamps[i - window_size + 1:i + 1]
            window_poses = [self.filtered_poses[t].pose for t in window_timestamps]
            window_confidences = [self.filtered_poses[t].confidence for t in window_timestamps]
            
            # Apply weighted smoothing
            smoothed_pose = self._smooth_pose_window(window_poses, window_confidences)
            smoothed_poses[timestamps[i]] = smoothed_pose
        
        logger.info(f"Applied smoothing to {len(smoothed_poses)} poses")
        return smoothed_poses
    
    def _smooth_pose_window(self, 
                           poses: List[torch.Tensor],
                           confidences: List[float]) -> torch.Tensor:
        """
        Smooth a window of poses using weighted averaging.
        
        Args:
            poses: List of poses to smooth
            confidences: List of confidence weights
            
        Returns:
            Smoothed pose
        """
        # Normalize weights
        total_confidence = sum(confidences)
        if total_confidence == 0:
            return poses[0]  # Return first pose if no confidence
        
        weights = [c / total_confidence for c in confidences]
        
        # Weighted average (simplified)
        smoothed_pose = torch.zeros_like(poses[0])
        for pose, weight in zip(poses, weights):
            smoothed_pose += weight * pose
        
        return smoothed_pose
    
    def clear_old_poses(self, current_timestamp: float) -> None:
        """
        Clear pose estimates older than max_pose_age.
        
        Args:
            current_timestamp: Current timestamp
        """
        timestamps_to_remove = []
        for timestamp in self.filtered_poses:
            if current_timestamp - timestamp > self.max_pose_age:
                timestamps_to_remove.append(timestamp)
        
        for timestamp in timestamps_to_remove:
            del self.filtered_poses[timestamp]
        
        if timestamps_to_remove:
            logger.debug(f"Cleared {len(timestamps_to_remove)} old pose estimates")
    
    def get_statistics(self) -> Dict[str, Any]:
        """
        Get statistics about the feedback loop.
        
        Returns:
            Dictionary with statistics
        """
        return {
            'num_filtered_poses': len(self.filtered_poses),
            'last_update_timestamp': self.last_update_timestamp,
            'update_count': self.update_count,
            'max_pose_age': self.max_pose_age,
            'min_confidence': self.min_confidence,
            'smoothing_window': self.smoothing_window,
            'conflict_threshold': self.conflict_threshold
        }
    
    def reset(self) -> None:
        """Reset the feedback loop state."""
        self.filtered_poses.clear()
        self.last_update_timestamp = None
        self.update_count = 0
        logger.info("Reset feedback loop state")


class ConsistencyChecker:
    """
    Checks consistency between different pose estimates.
    
    This class helps maintain consistency between visual SLAM and
    inertial pose estimates.
    """
    
    def __init__(self, device: str = "cuda"):
        self.device = device
        
        # Consistency thresholds
        self.translation_threshold = 0.1  # meters
        self.rotation_threshold = 0.1  # radians
        self.velocity_threshold = 0.5  # m/s
        
        # History for consistency checking
        self.pose_history = []  # List of (timestamp, pose) tuples
        self.max_history_size = 10
        
        logger.info(f"Initialized consistency checker on device: {device}")
    
    def check_consistency(self, 
                         visual_pose: torch.Tensor,
                         inertial_pose: torch.Tensor,
                         timestamp: float) -> Tuple[bool, Dict[str, float]]:
        """
        Check consistency between visual and inertial pose estimates.
        
        Args:
            visual_pose: Visual SLAM pose estimate
            inertial_pose: Inertial pose estimate
            timestamp: Current timestamp
            
        Returns:
            Tuple of (is_consistent, metrics)
        """
        # Compute relative pose difference
        relative_pose = torch.inverse(visual_pose) @ inertial_pose
        
        # Extract metrics
        translation_diff = torch.norm(relative_pose[:3, 3])
        rotation_diff = torch.norm(relative_pose[:3, :3] - torch.eye(3, device=self.device))
        
        # Check thresholds
        translation_consistent = translation_diff < self.translation_threshold
        rotation_consistent = rotation_diff < self.rotation_threshold
        
        is_consistent = translation_consistent and rotation_consistent
        
        # Compute velocity consistency if history is available
        velocity_consistent = True
        velocity_diff = 0.0
        if len(self.pose_history) > 0:
            last_timestamp, last_pose = self.pose_history[-1]
            dt = timestamp - last_timestamp
            
            if dt > 0:
                visual_velocity = torch.norm(visual_pose[:3, 3] - last_pose[:3, 3]) / dt
                inertial_velocity = torch.norm(inertial_pose[:3, 3] - last_pose[:3, 3]) / dt
                velocity_diff = abs(visual_velocity - inertial_velocity)
                velocity_consistent = velocity_diff < self.velocity_threshold
        
        # Update history
        self.pose_history.append((timestamp, visual_pose.clone()))
        if len(self.pose_history) > self.max_history_size:
            self.pose_history.pop(0)
        
        metrics = {
            'translation_diff': translation_diff.item(),
            'rotation_diff': rotation_diff.item(),
            'velocity_diff': velocity_diff,
            'translation_consistent': translation_consistent,
            'rotation_consistent': rotation_consistent,
            'velocity_consistent': velocity_consistent
        }
        
        return is_consistent, metrics
    
    def get_consistency_score(self, metrics: Dict[str, float]) -> float:
        """
        Compute a consistency score from metrics.
        
        Args:
            metrics: Consistency metrics
            
        Returns:
            Consistency score (0.0 to 1.0)
        """
        # Normalize differences to [0, 1] range
        translation_score = max(0, 1 - metrics['translation_diff'] / self.translation_threshold)
        rotation_score = max(0, 1 - metrics['rotation_diff'] / self.rotation_threshold)
        velocity_score = max(0, 1 - metrics['velocity_diff'] / self.velocity_threshold)
        
        # Weighted average
        consistency_score = (translation_score + rotation_score + velocity_score) / 3
        return consistency_score 