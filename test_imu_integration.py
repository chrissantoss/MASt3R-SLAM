#!/usr/bin/env python3
"""
Test script for IMU-SLAM integration

This script tests the integration between IMU data processing and the SLAM system.
It verifies that:
1. IMU data can be loaded
2. Pose priors can be generated
3. Integration with pose prior interface works
"""

import torch
import numpy as np
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from mast3r_slam.pose_prior_interface import PosePriorInterface
from mast3r_slam.imu_slam_integration import IMUSLAMIntegrator
import lietorch


def test_pose_prior_interface():
    """Test basic pose prior interface functionality."""
    print("Testing PosePriorInterface...")
    
    device = "cpu"
    interface = PosePriorInterface(device=device)
    
    # Create a test pose
    pose = lietorch.Sim3.Identity(1, device=device)
    
    # Add pose prior
    interface.add_imu_pose_prior(pose, timestamp=0.0)
    
    # Retrieve pose prior
    retrieved = interface.get_pose_prior(0.0)
    assert retrieved is not None, "Failed to retrieve pose prior"
    assert retrieved.timestamp == 0.0, "Timestamp mismatch"
    
    print("✅ PosePriorInterface test passed")
    return True


def test_imu_integrator_initialization():
    """Test IMU integrator initialization."""
    print("Testing IMUSLAMIntegrator initialization...")
    
    device = "cpu"
    
    # Test initialization without IMU file
    integrator = IMUSLAMIntegrator(device=device)
    assert integrator.device == device, "Device mismatch"
    assert integrator.imu_df is None, "IMU data should be None"
    
    print("✅ IMUSLAMIntegrator initialization test passed")
    return True


def test_imu_integrator_with_mock_data():
    """Test IMU integrator with mock data."""
    print("Testing IMUSLAMIntegrator with mock data...")
    
    device = "cpu"
    integrator = IMUSLAMIntegrator(device=device)
    
    # Set mock frame timestamps
    timestamps = [0.0, 0.1, 0.2, 0.3]
    integrator.set_frame_timestamps(timestamps)
    assert len(integrator.frame_timestamps) == 4, "Frame timestamps not set correctly"
    
    # Initialize pose
    initial_pose = lietorch.Sim3.Identity(1, device=device)
    integrator.initialize_pose(initial_pose, timestamp=0.0)
    assert integrator.current_pose is not None, "Pose not initialized"
    assert integrator.current_timestamp == 0.0, "Timestamp not initialized"
    
    print("✅ IMUSLAMIntegrator mock data test passed")
    return True


def test_quaternion_conversion():
    """Test quaternion to rotation matrix conversion."""
    print("Testing quaternion conversion...")
    
    device = "cpu"
    integrator = IMUSLAMIntegrator(device=device)
    
    # Test identity quaternion [w, x, y, z] = [1, 0, 0, 0]
    q = np.array([1.0, 0.0, 0.0, 0.0])
    R = integrator._quaternion_to_rotation_matrix(q)
    
    # Should be identity matrix
    assert np.allclose(R, np.eye(3)), "Identity quaternion should give identity matrix"
    
    print("✅ Quaternion conversion test passed")
    return True


def test_statistics():
    """Test statistics reporting."""
    print("Testing statistics...")
    
    device = "cpu"
    integrator = IMUSLAMIntegrator(device=device)
    
    stats = integrator.get_statistics()
    assert "num_pose_priors_added" in stats, "Statistics missing num_pose_priors_added"
    assert "num_frames_processed" in stats, "Statistics missing num_frames_processed"
    assert stats["num_pose_priors_added"] == 0, "Initial pose priors should be 0"
    
    print("✅ Statistics test passed")
    return True


def main():
    """Run all tests."""
    print("=" * 60)
    print("IMU-SLAM Integration Tests")
    print("=" * 60)
    print()
    
    tests = [
        test_pose_prior_interface,
        test_imu_integrator_initialization,
        test_imu_integrator_with_mock_data,
        test_quaternion_conversion,
        test_statistics
    ]
    
    passed = 0
    failed = 0
    
    for test in tests:
        try:
            if test():
                passed += 1
            else:
                failed += 1
                print(f"❌ {test.__name__} failed")
        except Exception as e:
            failed += 1
            print(f"❌ {test.__name__} failed with error: {e}")
            import traceback
            traceback.print_exc()
        print()
    
    print("=" * 60)
    print(f"Test Results: {passed} passed, {failed} failed")
    print("=" * 60)
    
    if failed == 0:
        print("✅ All tests passed!")
        return 0
    else:
        print("❌ Some tests failed")
        return 1


if __name__ == "__main__":
    sys.exit(main())

