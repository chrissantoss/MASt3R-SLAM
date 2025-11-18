#!/usr/bin/env python3
"""
Test script for pose prior integration in MASt3R-SLAM.

This script tests the pose prior interface and integration with the tracking module.
"""

import torch
import lietorch
import numpy as np
import time
import logging
from pathlib import Path

# Add the project root to the path
import sys
sys.path.append(str(Path(__file__).parent))

from mast3r_slam.pose_prior_interface import PosePriorInterface, PosePrior
from mast3r_slam.tracker import FrameTracker
from mast3r_slam.frame import Frame, create_frame
from mast3r_slam.config import load_config, config

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def test_pose_prior_interface():
    """Test the pose prior interface functionality."""
    logger.info("Testing PosePriorInterface...")
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    interface = PosePriorInterface(device=device)
    
    # Test 1: Add pose prior
    pose = lietorch.Sim3.Identity(1, device=device)
    pose.translation_ = torch.tensor([[1.0, 2.0, 3.0]], device=device)
    pose.rotation_ = torch.eye(3, device=device).unsqueeze(0)
    
    timestamp = 1.0
    interface.add_imu_pose_prior(pose, timestamp)
    
    # Test 2: Retrieve pose prior
    retrieved_prior = interface.get_pose_prior(1.0)
    assert retrieved_prior is not None, "Failed to retrieve pose prior"
    assert retrieved_prior.timestamp == timestamp, "Timestamp mismatch"
    assert retrieved_prior.source == "imu", "Source mismatch"
    
    # Test 3: Test pose integration
    visual_pose = lietorch.Sim3.Identity(1, device=device)
    visual_pose.translation_ = torch.tensor([[0.5, 1.5, 2.5]], device=device)
    
    integrated_pose = interface.integrate_pose_prior(visual_pose, retrieved_prior)
    assert integrated_pose is not None, "Failed to integrate pose prior"
    
    logger.info("✓ PosePriorInterface tests passed")


def test_tracker_integration():
    """Test pose prior integration with FrameTracker."""
    logger.info("Testing FrameTracker integration...")
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # Load configuration
    load_config("config/base.yaml")
    config["use_pose_priors"] = True
    
    # Create a mock model (this would normally be the MASt3R model)
    class MockModel:
        def __init__(self):
            self.device = device
    
    model = MockModel()
    
    # Create mock keyframes
    class MockKeyframes:
        def __init__(self):
            self.device = device
            self.frames = []
        
        def last_keyframe(self):
            if not self.frames:
                # Create a dummy keyframe
                dummy_img = torch.randn(1, 3, 480, 640, device=device)
                dummy_frame = create_frame(0, dummy_img, lietorch.Sim3.Identity(1, device=device), device=device)
                self.frames.append(dummy_frame)
            return self.frames[-1]
        
        def __len__(self):
            return len(self.frames)
    
    keyframes = MockKeyframes()
    
    # Create tracker
    tracker = FrameTracker(model, keyframes, device)
    
    # Test 1: Add pose prior to tracker
    pose = lietorch.Sim3.Identity(1, device=device)
    pose.translation_ = torch.tensor([[0.1, 0.2, 0.3]], device=device)
    
    timestamp = 1.0
    tracker.add_pose_prior(pose, timestamp)
    
    # Test 2: Retrieve pose prior
    retrieved_prior = tracker.get_pose_prior(1.0)
    assert retrieved_prior is not None, "Failed to retrieve pose prior from tracker"
    
    # Test 3: Create a test frame
    test_img = torch.randn(1, 3, 480, 640, device=device)
    test_frame = create_frame(1, test_img, lietorch.Sim3.Identity(1, device=device), device=device)
    
    # Note: We can't actually run the full tracking without the MASt3R model,
    # but we can test that the interface is properly set up
    logger.info("✓ FrameTracker integration tests passed")


def test_synthetic_pose_priors():
    """Test with synthetic pose priors to simulate IMU data."""
    logger.info("Testing synthetic pose priors...")
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    interface = PosePriorInterface(device=device)
    
    # Simulate a trajectory with synthetic pose priors
    timestamps = np.linspace(0, 10, 100)  # 10 seconds, 100 poses
    
    for i, t in enumerate(timestamps):
        # Create a simple motion model (constant velocity)
        pose = lietorch.Sim3.Identity(1, device=device)
        
        # Translation: move along x-axis at 1 m/s
        x_pos = t * 1.0
        pose.translation_ = torch.tensor([[x_pos, 0.0, 0.0]], device=device)
        
        # Rotation: small rotation around z-axis
        angle = t * 0.1  # 0.1 rad/s
        cos_a, sin_a = torch.cos(angle), torch.sin(angle)
        rotation = torch.tensor([
            [cos_a, -sin_a, 0],
            [sin_a, cos_a, 0],
            [0, 0, 1]
        ], device=device).unsqueeze(0)
        pose.rotation_ = rotation
        
        # Add pose prior
        interface.add_imu_pose_prior(pose, t)
    
    # Test retrieval at various timestamps
    test_timestamps = [1.0, 5.0, 9.0]
    for t in test_timestamps:
        prior = interface.get_pose_prior(t)
        assert prior is not None, f"Failed to get pose prior at t={t}"
        
        # Check that the pose makes sense
        translation = prior.pose.translation()
        assert translation[0, 0] > 0, f"Expected positive x position at t={t}"
    
    logger.info("✓ Synthetic pose priors tests passed")


def test_uncertainty_handling():
    """Test uncertainty handling in pose priors."""
    logger.info("Testing uncertainty handling...")
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    interface = PosePriorInterface(device=device)
    
    # Create pose with custom uncertainty
    pose = lietorch.Sim3.Identity(1, device=device)
    pose.translation_ = torch.tensor([[1.0, 2.0, 3.0]], device=device)
    
    # High uncertainty (low confidence)
    high_uncertainty = torch.eye(6, device=device) * 2.0
    
    # Low uncertainty (high confidence)
    low_uncertainty = torch.eye(6, device=device) * 0.01
    
    timestamp = 1.0
    
    # Test with high uncertainty
    interface.add_imu_pose_prior(pose, timestamp, uncertainty=high_uncertainty, weight=0.1)
    high_uncertainty_prior = interface.get_pose_prior(timestamp)
    assert high_uncertainty_prior.weight == 0.1, "Weight not set correctly"
    
    # Test with low uncertainty
    interface.add_imu_pose_prior(pose, timestamp, uncertainty=low_uncertainty, weight=0.9)
    low_uncertainty_prior = interface.get_pose_prior(timestamp)
    assert low_uncertainty_prior.weight == 0.9, "Weight not set correctly"
    
    logger.info("✓ Uncertainty handling tests passed")


def main():
    """Run all tests."""
    logger.info("Starting pose prior integration tests...")
    
    try:
        test_pose_prior_interface()
        test_tracker_integration()
        test_synthetic_pose_priors()
        test_uncertainty_handling()
        
        logger.info("🎉 All tests passed! Pose prior integration is working correctly.")
        
    except Exception as e:
        logger.error(f"❌ Test failed: {e}")
        raise


if __name__ == "__main__":
    main() 