#!/usr/bin/env python3
"""
Test script for feedback loop in MASt3R-SLAM.

This script tests the feedback loop mechanism and consistency checking.
"""

import torch
import numpy as np
import time
import logging
from pathlib import Path

# Add the project root to the path
import sys
sys.path.append(str(Path(__file__).parent))

from mast3r_slam.feedback_loop import FeedbackLoop, ConsistencyChecker, FilteredPose

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def test_feedback_loop():
    """Test feedback loop functionality."""
    logger.info("Testing feedback loop...")
    
    device = "cpu"
    feedback_loop = FeedbackLoop(device=device)
    feedback_loop.conflict_threshold = 1.0  # Increase threshold for testing
    
    # Test initial state
    stats = feedback_loop.get_statistics()
    assert stats['num_filtered_poses'] == 0, "Initial pose count should be zero"
    assert stats['update_count'] == 0, "Initial update count should be zero"
    
    # Test adding filtered pose
    pose = torch.eye(4, device=device)
    pose[:3, 3] = torch.tensor([1.0, 2.0, 3.0])  # Translation
    uncertainty = torch.eye(6, device=device) * 0.1
    timestamp = 1.0
    
    feedback_loop.add_filtered_pose(pose, uncertainty, timestamp, "vio", 0.8)
    
    # Test retrieving filtered pose
    retrieved_pose = feedback_loop.get_filtered_pose(1.0)
    assert retrieved_pose is not None, "Should retrieve added pose"
    assert retrieved_pose.timestamp == timestamp, "Timestamp should match"
    assert retrieved_pose.source == "vio", "Source should match"
    assert retrieved_pose.confidence == 0.8, "Confidence should match"
    
    # Test SLAM state update
    current_pose = torch.eye(4, device=device)
    current_pose[:3, 3] = torch.tensor([0.9, 1.9, 2.9])  # Similar translation
    
    updated_pose = feedback_loop.update_slam_state(current_pose, 1.0, 0.9)
    assert updated_pose is not None, "Should apply feedback update"
    
    # Check that pose was updated
    assert not torch.allclose(updated_pose, current_pose), "Pose should be updated"
    
    logger.info("✓ Feedback loop tests passed")


def test_consistency_checker():
    """Test consistency checker functionality."""
    logger.info("Testing consistency checker...")
    
    device = "cpu"
    checker = ConsistencyChecker(device=device)
    
    # Test consistent poses
    visual_pose = torch.eye(4, device=device)
    visual_pose[:3, 3] = torch.tensor([1.0, 0.0, 0.0])
    
    inertial_pose = torch.eye(4, device=device)
    inertial_pose[:3, 3] = torch.tensor([1.05, 0.0, 0.0])  # Small difference
    
    is_consistent, metrics = checker.check_consistency(visual_pose, inertial_pose, 1.0)
    assert is_consistent, "Poses should be consistent"
    assert metrics['translation_diff'] < 0.1, "Translation difference should be small"
    
    # Test inconsistent poses
    inconsistent_pose = torch.eye(4, device=device)
    inconsistent_pose[:3, 3] = torch.tensor([2.0, 0.0, 0.0])  # Large difference
    
    is_consistent, metrics = checker.check_consistency(visual_pose, inconsistent_pose, 2.0)
    assert not is_consistent, "Poses should be inconsistent"
    assert metrics['translation_diff'] > 0.1, "Translation difference should be large"
    
    # Test consistency score
    score = checker.get_consistency_score(metrics)
    assert 0 <= score <= 1, "Consistency score should be in [0, 1]"
    
    logger.info("✓ Consistency checker tests passed")


def test_pose_conflicts():
    """Test pose conflict detection."""
    logger.info("Testing pose conflicts...")
    
    device = "cpu"
    feedback_loop = FeedbackLoop(device=device)
    
    # Test no conflict
    pose1 = torch.eye(4, device=device)
    pose1[:3, 3] = torch.tensor([1.0, 0.0, 0.0])
    
    pose2 = torch.eye(4, device=device)
    pose2[:3, 3] = torch.tensor([1.05, 0.0, 0.0])  # Small difference
    
    has_conflict = feedback_loop._has_pose_conflict(pose1, pose2)
    assert not has_conflict, "Poses should not conflict"
    
    # Test conflict
    pose3 = torch.eye(4, device=device)
    pose3[:3, 3] = torch.tensor([2.0, 0.0, 0.0])  # Large difference
    
    has_conflict = feedback_loop._has_pose_conflict(pose1, pose3)
    assert has_conflict, "Poses should conflict"
    
    logger.info("✓ Pose conflict tests passed")


def test_pose_smoothing():
    """Test pose smoothing functionality."""
    logger.info("Testing pose smoothing...")
    
    device = "cpu"
    feedback_loop = FeedbackLoop(device=device)
    
    # Add multiple poses with different confidences
    for i in range(10):
        pose = torch.eye(4, device=device)
        pose[:3, 3] = torch.tensor([i * 0.1, 0.0, 0.0])  # Increasing x position
        uncertainty = torch.eye(6, device=device) * 0.1
        confidence = 0.5 + 0.1 * (i % 3)  # Varying confidence
        
        feedback_loop.add_filtered_pose(pose, uncertainty, i * 0.1, "vio", confidence)
    
    # Apply smoothing
    smoothed_poses = feedback_loop.smooth_poses(window_size=3)
    
    # Check that smoothing was applied
    assert len(smoothed_poses) > 0, "Should have smoothed poses"
    
    # Check that smoothed poses are different from original
    original_pose = feedback_loop.get_filtered_pose(0.5)
    if original_pose is not None:
        smoothed_pose = smoothed_poses.get(0.5)
        if smoothed_pose is not None:
            assert not torch.allclose(original_pose.pose, smoothed_pose), "Smoothed pose should be different"
    
    logger.info("✓ Pose smoothing tests passed")


def test_aging_mechanism():
    """Test aging mechanism for pose estimates."""
    logger.info("Testing aging mechanism...")
    
    device = "cpu"
    feedback_loop = FeedbackLoop(device=device)
    
    # Add poses at different timestamps
    pose = torch.eye(4, device=device)
    uncertainty = torch.eye(6, device=device) * 0.1
    
    feedback_loop.add_filtered_pose(pose, uncertainty, 1.0, "vio", 0.8)
    feedback_loop.add_filtered_pose(pose, uncertainty, 2.0, "vio", 0.8)
    feedback_loop.add_filtered_pose(pose, uncertainty, 3.0, "vio", 0.8)
    
    # Check that all poses are available
    assert feedback_loop.get_filtered_pose(1.0) is not None, "Pose at t=1.0 should be available"
    assert feedback_loop.get_filtered_pose(2.0) is not None, "Pose at t=2.0 should be available"
    assert feedback_loop.get_filtered_pose(3.0) is not None, "Pose at t=3.0 should be available"
    
    # Clear old poses (older than 0.5s from current time)
    feedback_loop.clear_old_poses(3.0)
    
    # Check that old poses are cleared
    assert feedback_loop.get_filtered_pose(1.0) is None, "Pose at t=1.0 should be cleared"
    assert feedback_loop.get_filtered_pose(2.0) is None, "Pose at t=2.0 should be cleared"
    assert feedback_loop.get_filtered_pose(3.0) is not None, "Pose at t=3.0 should still be available"
    
    logger.info("✓ Aging mechanism tests passed")


def test_confidence_thresholds():
    """Test confidence threshold filtering."""
    logger.info("Testing confidence thresholds...")
    
    device = "cpu"
    feedback_loop = FeedbackLoop(device=device)
    
    # Add pose with low confidence
    pose = torch.eye(4, device=device)
    uncertainty = torch.eye(6, device=device) * 0.1
    timestamp = 1.0
    
    feedback_loop.add_filtered_pose(pose, uncertainty, timestamp, "vio", 0.1)  # Low confidence
    
    # Try to update SLAM state
    current_pose = torch.eye(4, device=device)
    updated_pose = feedback_loop.update_slam_state(current_pose, timestamp, 0.9)
    
    # Should not apply update due to low confidence
    assert updated_pose is None, "Should not apply update with low confidence"
    
    # Add pose with high confidence
    feedback_loop.add_filtered_pose(pose, uncertainty, timestamp, "vio", 0.9)  # High confidence
    
    # Try to update SLAM state again
    updated_pose = feedback_loop.update_slam_state(current_pose, timestamp, 0.9)
    
    # Should apply update due to high confidence
    assert updated_pose is not None, "Should apply update with high confidence"
    
    logger.info("✓ Confidence threshold tests passed")


def test_reset_functionality():
    """Test reset functionality."""
    logger.info("Testing reset functionality...")
    
    device = "cpu"
    feedback_loop = FeedbackLoop(device=device)
    
    # Add some poses
    pose = torch.eye(4, device=device)
    uncertainty = torch.eye(6, device=device) * 0.1
    
    feedback_loop.add_filtered_pose(pose, uncertainty, 1.0, "vio", 0.8)
    feedback_loop.update_slam_state(pose, 1.0, 0.9)
    
    # Check that state is not empty
    stats = feedback_loop.get_statistics()
    assert stats['num_filtered_poses'] > 0, "Should have poses before reset"
    assert stats['update_count'] > 0, "Should have updates before reset"
    
    # Reset
    feedback_loop.reset()
    
    # Check that state is empty
    stats = feedback_loop.get_statistics()
    assert stats['num_filtered_poses'] == 0, "Should have no poses after reset"
    assert stats['update_count'] == 0, "Should have no updates after reset"
    
    logger.info("✓ Reset functionality tests passed")


def main():
    """Run all tests."""
    logger.info("Starting feedback loop tests...")
    
    try:
        test_feedback_loop()
        test_consistency_checker()
        test_pose_conflicts()
        test_pose_smoothing()
        test_aging_mechanism()
        test_confidence_thresholds()
        test_reset_functionality()
        
        logger.info("🎉 All feedback loop tests passed!")
        
    except Exception as e:
        logger.error(f"❌ Test failed: {e}")
        raise


if __name__ == "__main__":
    main() 