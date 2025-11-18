#!/usr/bin/env python3
"""
Simplified test script for pose prior interface design.

This script tests the pose prior interface design without requiring lietorch.
"""

import torch
import numpy as np
import time
import logging
from pathlib import Path
from dataclasses import dataclass
from typing import Optional, Dict, Any

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class SimplePose:
    """
    Simplified pose representation for testing.
    """
    translation: torch.Tensor  # [3]
    rotation: torch.Tensor     # [3, 3]
    timestamp: float
    source: str
    weight: float = 1.0


class SimplePosePriorInterface:
    """
    Simplified pose prior interface for testing.
    """
    
    def __init__(self, device: str = "cpu"):
        self.device = device
        self.pose_priors = {}  # timestamp -> SimplePose
        self.last_pose = None
        self.last_timestamp = None
        
        # Configuration parameters
        self.default_imu_weight = 0.3
        self.max_prior_age = 0.1
        
        logger.info(f"Initialized SimplePosePriorInterface on device: {device}")
    
    def add_imu_pose_prior(self, 
                          translation: torch.Tensor,
                          rotation: torch.Tensor,
                          timestamp: float,
                          weight: Optional[float] = None) -> None:
        """Add an IMU-based pose prior."""
        if weight is None:
            weight = self.default_imu_weight
        
        pose_prior = SimplePose(
            translation=translation.clone(),
            rotation=rotation.clone(),
            timestamp=timestamp,
            source="imu",
            weight=weight
        )
        
        self.pose_priors[timestamp] = pose_prior
        self.last_pose = pose_prior
        self.last_timestamp = timestamp
        
        logger.debug(f"Added IMU pose prior at timestamp {timestamp}")
    
    def get_pose_prior(self, timestamp: float) -> Optional[SimplePose]:
        """Get the pose prior closest to the given timestamp."""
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
    
    def integrate_pose_prior(self, 
                           visual_translation: torch.Tensor,
                           visual_rotation: torch.Tensor,
                           pose_prior: SimplePose) -> tuple[torch.Tensor, torch.Tensor]:
        """Integrate pose prior with visual pose estimate."""
        # Simple weighted average
        weight = pose_prior.weight
        
        # Integrate translation
        integrated_translation = (1 - weight) * visual_translation + weight * pose_prior.translation
        
        # Integrate rotation (simplified - in practice, use proper rotation averaging)
        integrated_rotation = (1 - weight) * visual_rotation + weight * pose_prior.rotation
        
        logger.debug(f"Integrated pose prior with weight {weight}")
        return integrated_translation, integrated_rotation
    
    def clear_old_priors(self, current_timestamp: float) -> None:
        """Clear pose priors older than max_prior_age."""
        timestamps_to_remove = []
        for timestamp in self.pose_priors:
            if current_timestamp - timestamp > self.max_prior_age:
                timestamps_to_remove.append(timestamp)
        
        for timestamp in timestamps_to_remove:
            del self.pose_priors[timestamp]
        
        if timestamps_to_remove:
            logger.debug(f"Cleared {len(timestamps_to_remove)} old pose priors")
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get statistics about pose priors."""
        return {
            "num_priors": len(self.pose_priors),
            "last_timestamp": self.last_timestamp,
            "max_prior_age": self.max_prior_age,
            "default_imu_weight": self.default_imu_weight
        }


def test_pose_prior_interface():
    """Test the simplified pose prior interface."""
    logger.info("Testing SimplePosePriorInterface...")
    
    device = "cpu"
    interface = SimplePosePriorInterface(device=device)
    
    # Test 1: Add pose prior
    translation = torch.tensor([1.0, 2.0, 3.0], device=device)
    rotation = torch.eye(3, device=device)
    timestamp = 1.0
    
    interface.add_imu_pose_prior(translation, rotation, timestamp)
    
    # Test 2: Retrieve pose prior
    retrieved_prior = interface.get_pose_prior(1.0)
    assert retrieved_prior is not None, "Failed to retrieve pose prior"
    assert retrieved_prior.timestamp == timestamp, "Timestamp mismatch"
    assert retrieved_prior.source == "imu", "Source mismatch"
    
    # Test 3: Test pose integration
    visual_translation = torch.tensor([0.5, 1.5, 2.5], device=device)
    visual_rotation = torch.eye(3, device=device)
    
    integrated_trans, integrated_rot = interface.integrate_pose_prior(
        visual_translation, visual_rotation, retrieved_prior
    )
    
    assert integrated_trans is not None, "Failed to integrate translation"
    assert integrated_rot is not None, "Failed to integrate rotation"
    
    logger.info("✓ SimplePosePriorInterface tests passed")


def test_synthetic_trajectory():
    """Test with synthetic trajectory."""
    logger.info("Testing synthetic trajectory...")
    
    device = "cpu"
    interface = SimplePosePriorInterface(device=device)
    
    # Simulate a trajectory
    timestamps = np.linspace(0, 10, 100)  # 10 seconds, 100 poses
    
    for i, t in enumerate(timestamps):
        # Create a simple motion model (constant velocity)
        x_pos = t * 1.0  # Move along x-axis at 1 m/s
        translation = torch.tensor([x_pos, 0.0, 0.0], device=device)
        
        # Small rotation around z-axis
        angle = torch.tensor(t * 0.1, device=device)  # 0.1 rad/s
        cos_a, sin_a = torch.cos(angle), torch.sin(angle)
        rotation = torch.tensor([
            [cos_a.item(), -sin_a.item(), 0],
            [sin_a.item(), cos_a.item(), 0],
            [0, 0, 1]
        ], device=device)
        
        # Add pose prior
        interface.add_imu_pose_prior(translation, rotation, t)
    
    # Test retrieval at various timestamps
    test_timestamps = [1.0, 5.0, 9.0]
    for t in test_timestamps:
        prior = interface.get_pose_prior(t)
        assert prior is not None, f"Failed to get pose prior at t={t}"
        
        # Check that the pose makes sense
        assert prior.translation[0] > 0, f"Expected positive x position at t={t}"
    
    logger.info("✓ Synthetic trajectory tests passed")


def test_uncertainty_handling():
    """Test uncertainty handling through weights."""
    logger.info("Testing uncertainty handling...")
    
    device = "cpu"
    interface = SimplePosePriorInterface(device=device)
    
    # Create pose with different weights
    translation = torch.tensor([1.0, 2.0, 3.0], device=device)
    rotation = torch.eye(3, device=device)
    timestamp = 1.0
    
    # High uncertainty (low weight)
    interface.add_imu_pose_prior(translation, rotation, timestamp, weight=0.1)
    low_weight_prior = interface.get_pose_prior(timestamp)
    assert low_weight_prior.weight == 0.1, "Low weight not set correctly"
    
    # Low uncertainty (high weight)
    interface.add_imu_pose_prior(translation, rotation, timestamp, weight=0.9)
    high_weight_prior = interface.get_pose_prior(timestamp)
    assert high_weight_prior.weight == 0.9, "High weight not set correctly"
    
    logger.info("✓ Uncertainty handling tests passed")


def test_aging_mechanism():
    """Test the aging mechanism for pose priors."""
    logger.info("Testing aging mechanism...")
    
    device = "cpu"
    interface = SimplePosePriorInterface(device=device)
    
    # Add pose priors at different timestamps
    translation = torch.tensor([1.0, 2.0, 3.0], device=device)
    rotation = torch.eye(3, device=device)
    
    interface.add_imu_pose_prior(translation, rotation, 1.0)
    interface.add_imu_pose_prior(translation, rotation, 2.0)
    interface.add_imu_pose_prior(translation, rotation, 3.0)
    
    # Check that all priors are available
    assert interface.get_pose_prior(1.0) is not None, "Prior at t=1.0 should be available"
    assert interface.get_pose_prior(2.0) is not None, "Prior at t=2.0 should be available"
    assert interface.get_pose_prior(3.0) is not None, "Prior at t=3.0 should be available"
    
    # Clear old priors (older than 0.1s from current time)
    interface.clear_old_priors(3.0)
    
    # Check that old priors are cleared
    assert interface.get_pose_prior(1.0) is None, "Prior at t=1.0 should be cleared"
    assert interface.get_pose_prior(2.0) is None, "Prior at t=2.0 should be cleared"
    assert interface.get_pose_prior(3.0) is not None, "Prior at t=3.0 should still be available"
    
    logger.info("✓ Aging mechanism tests passed")


def main():
    """Run all tests."""
    logger.info("Starting simplified pose prior interface tests...")
    
    try:
        test_pose_prior_interface()
        test_synthetic_trajectory()
        test_uncertainty_handling()
        test_aging_mechanism()
        
        logger.info("🎉 All tests passed! Pose prior interface design is working correctly.")
        
    except Exception as e:
        logger.error(f"❌ Test failed: {e}")
        raise


if __name__ == "__main__":
    main() 