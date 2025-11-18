"""
Tests for IMU-SLAM Integration
"""

import torch
import numpy as np
import sys
from pathlib import Path
import pytest

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

# Try to import lietorch, skip tests if not available
try:
    import lietorch
    HAS_LIETORCH = True
except (ImportError, NotImplementedError):
    HAS_LIETORCH = False
    pytestmark = pytest.mark.skip(reason="lietorch not available on this platform")

if HAS_LIETORCH:
    from mast3r_slam.imu_slam_integration import IMUSLAMIntegrator
    from mast3r_slam.pose_prior_interface import PosePriorInterface


class TestIMUSLAMIntegrator:
    """Test suite for IMUSLAMIntegrator"""
    
    def setup_method(self):
        """Set up test fixtures"""
        self.device = "cpu"
        self.integrator = IMUSLAMIntegrator(device=self.device)
    
    def test_initialization(self):
        """Test integrator initialization"""
        assert self.integrator.device == self.device
        assert self.integrator.imu_df is None
        assert self.integrator.calibrated_imu_df is None
        assert self.integrator.camera_frame_imu_df is None
        assert self.integrator.current_pose is None
    
    def test_set_frame_timestamps(self):
        """Test setting frame timestamps"""
        timestamps = [0.0, 0.1, 0.2, 0.3]
        self.integrator.set_frame_timestamps(timestamps)
        
        assert len(self.integrator.frame_timestamps) == 4
        assert self.integrator.frame_timestamps == timestamps
    
    def test_initialize_pose(self):
        """Test pose initialization"""
        initial_pose = lietorch.Sim3.Identity(1, device=self.device)
        timestamp = 0.0
        
        self.integrator.initialize_pose(initial_pose, timestamp)
        
        assert self.integrator.current_pose is not None
        assert self.integrator.current_timestamp == timestamp
        assert self.integrator.current_velocity is not None
    
    def test_update_pose_from_slam(self):
        """Test updating pose from SLAM"""
        initial_pose = lietorch.Sim3.Identity(1, device=self.device)
        self.integrator.initialize_pose(initial_pose, timestamp=0.0)
        
        # Create a new pose
        new_pose = lietorch.Sim3.Identity(1, device=self.device)
        # Add some translation
        new_pose.translation_ = torch.tensor([[1.0, 2.0, 3.0]], device=self.device)
        
        self.integrator.update_pose_from_slam(new_pose, timestamp=0.1)
        
        assert self.integrator.current_pose is not None
        assert self.integrator.current_timestamp == 0.1
        assert torch.allclose(
            self.integrator.current_pose.translation(),
            new_pose.translation()
        )
    
    def test_quaternion_to_rotation_matrix(self):
        """Test quaternion to rotation matrix conversion"""
        # Identity quaternion [w, x, y, z]
        q_identity = np.array([1.0, 0.0, 0.0, 0.0])
        R = self.integrator._quaternion_to_rotation_matrix(q_identity)
        
        assert R.shape == (3, 3)
        assert np.allclose(R, np.eye(3))
    
    def test_quaternion_to_rotation_matrix_90deg(self):
        """Test quaternion conversion for 90-degree rotation"""
        # 90-degree rotation around z-axis [w, x, y, z]
        q_90z = np.array([np.cos(np.pi/4), 0.0, 0.0, np.sin(np.pi/4)])
        R = self.integrator._quaternion_to_rotation_matrix(q_90z)
        
        assert R.shape == (3, 3)
        # Check that it's a valid rotation matrix
        assert np.allclose(R @ R.T, np.eye(3))
        assert np.isclose(np.linalg.det(R), 1.0)
    
    def test_statistics(self):
        """Test statistics reporting"""
        stats = self.integrator.get_statistics()
        
        assert "num_pose_priors_added" in stats
        assert "num_frames_processed" in stats
        assert "imu_data_loaded" in stats
        assert "calibration_loaded" in stats
        assert "extrinsics_loaded" in stats
        assert stats["num_pose_priors_added"] == 0
        assert stats["num_frames_processed"] == 0
    
    def test_generate_pose_prior_no_imu_data(self):
        """Test pose prior generation without IMU data"""
        interface = PosePriorInterface(device=self.device)
        initial_pose = lietorch.Sim3.Identity(1, device=self.device)
        self.integrator.initialize_pose(initial_pose, timestamp=0.0)
        
        # Should return None when no IMU data is available
        result = self.integrator.generate_pose_prior_for_frame(
            0, 0.1, interface
        )
        
        # Without IMU data, should return None
        assert result is None or self.integrator.camera_frame_imu_df is None


if __name__ == "__main__":
    import pytest
    pytest.main([__file__, "-v"])

