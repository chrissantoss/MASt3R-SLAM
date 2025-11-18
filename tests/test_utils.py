"""
Tests for utility functions
"""

import sys
import numpy as np
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))


class TestUtils:
    """Test suite for utility functions"""
    
    def test_quaternion_conversion(self):
        """Test quaternion to rotation matrix conversion"""
        # Identity quaternion [w, x, y, z]
        q = np.array([1.0, 0.0, 0.0, 0.0])
        
        # Convert to rotation matrix
        w, x, y, z = q
        R = np.array([
            [1 - 2*(y**2 + z**2), 2*(x*y - w*z), 2*(x*z + w*y)],
            [2*(x*y + w*z), 1 - 2*(x**2 + z**2), 2*(y*z - w*x)],
            [2*(x*z - w*y), 2*(y*z + w*x), 1 - 2*(x**2 + y**2)]
        ])
        
        # Should be identity
        assert np.allclose(R, np.eye(3))
    
    def test_quaternion_normalization(self):
        """Test quaternion normalization"""
        # Unnormalized quaternion
        q = np.array([2.0, 0.0, 0.0, 0.0])
        q_norm = q / np.linalg.norm(q)
        
        assert np.isclose(np.linalg.norm(q_norm), 1.0)
        assert np.allclose(q_norm, np.array([1.0, 0.0, 0.0, 0.0]))
    
    def test_rotation_matrix_properties(self):
        """Test rotation matrix properties"""
        # Create a random rotation matrix using QR decomposition
        A = np.random.randn(3, 3)
        Q, R = np.linalg.qr(A)
        
        # Q should be orthogonal
        assert np.allclose(Q @ Q.T, np.eye(3))
        assert np.isclose(np.linalg.det(Q), 1.0) or np.isclose(np.linalg.det(Q), -1.0)
    
    def test_timestamp_synchronization(self):
        """Test timestamp synchronization logic"""
        imu_timestamps = np.array([0.0, 0.01, 0.02, 0.03, 0.04])
        frame_timestamp = 0.015
        
        # Find closest IMU timestamp
        idx = np.argmin(np.abs(imu_timestamps - frame_timestamp))
        
        assert idx == 1 or idx == 2  # Should be closest to 0.01 or 0.02


if __name__ == "__main__":
    import pytest
    pytest.main([__file__, "-v"])

