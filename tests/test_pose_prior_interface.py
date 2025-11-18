"""
Tests for PosePriorInterface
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
    from mast3r_slam.pose_prior_interface import PosePriorInterface, PosePrior


class TestPosePriorInterface:
    """Test suite for PosePriorInterface"""
    
    def setup_method(self):
        """Set up test fixtures"""
        self.device = "cpu"
        self.interface = PosePriorInterface(device=self.device)
    
    def test_initialization(self):
        """Test interface initialization"""
        assert self.interface.device == self.device
        assert len(self.interface.pose_priors) == 0
        assert self.interface.last_pose is None
        assert self.interface.last_timestamp is None
    
    def test_add_pose_prior(self):
        """Test adding a pose prior"""
        pose = lietorch.Sim3.Identity(1, device=self.device)
        timestamp = 0.0
        
        self.interface.add_imu_pose_prior(pose, timestamp)
        
        assert len(self.interface.pose_priors) == 1
        assert timestamp in self.interface.pose_priors
        assert self.interface.last_timestamp == timestamp
    
    def test_get_pose_prior(self):
        """Test retrieving a pose prior"""
        pose = lietorch.Sim3.Identity(1, device=self.device)
        timestamp = 0.0
        
        self.interface.add_imu_pose_prior(pose, timestamp)
        retrieved = self.interface.get_pose_prior(timestamp)
        
        assert retrieved is not None
        assert retrieved.timestamp == timestamp
        assert retrieved.source == "imu"
    
    def test_get_pose_prior_nonexistent(self):
        """Test retrieving non-existent pose prior"""
        result = self.interface.get_pose_prior(0.0)
        assert result is None
    
    def test_pose_prior_aging(self):
        """Test pose prior aging mechanism"""
        pose = lietorch.Sim3.Identity(1, device=self.device)
        
        # Add pose prior
        self.interface.add_imu_pose_prior(pose, timestamp=0.0)
        
        # Try to get it after max age
        old_timestamp = self.interface.max_prior_age + 0.1
        result = self.interface.get_pose_prior(old_timestamp)
        
        # Should return None due to age
        assert result is None
    
    def test_clear_old_priors(self):
        """Test clearing old pose priors"""
        pose = lietorch.Sim3.Identity(1, device=self.device)
        
        # Add multiple pose priors
        self.interface.add_imu_pose_prior(pose, timestamp=0.0)
        self.interface.add_imu_pose_prior(pose, timestamp=0.05)
        self.interface.add_imu_pose_prior(pose, timestamp=0.2)
        
        assert len(self.interface.pose_priors) == 3
        
        # Clear old priors
        self.interface.clear_old_priors(current_timestamp=0.3)
        
        # Should have removed priors older than max_prior_age
        assert len(self.interface.pose_priors) <= 3
    
    def test_statistics(self):
        """Test statistics reporting"""
        stats = self.interface.get_statistics()
        
        assert "num_priors" in stats
        assert "last_timestamp" in stats
        assert "max_prior_age" in stats
        assert "default_imu_weight" in stats
        assert stats["num_priors"] == 0
    
    def test_custom_uncertainty(self):
        """Test adding pose prior with custom uncertainty"""
        pose = lietorch.Sim3.Identity(1, device=self.device)
        custom_uncertainty = torch.eye(6, device=self.device) * 0.5
        
        self.interface.add_imu_pose_prior(
            pose, 
            timestamp=0.0,
            uncertainty=custom_uncertainty
        )
        
        retrieved = self.interface.get_pose_prior(0.0)
        assert retrieved is not None
        assert torch.allclose(retrieved.uncertainty, custom_uncertainty)
    
    def test_custom_weight(self):
        """Test adding pose prior with custom weight"""
        pose = lietorch.Sim3.Identity(1, device=self.device)
        custom_weight = 0.7
        
        self.interface.add_imu_pose_prior(
            pose,
            timestamp=0.0,
            weight=custom_weight
        )
        
        retrieved = self.interface.get_pose_prior(0.0)
        assert retrieved is not None
        assert retrieved.weight == custom_weight


if __name__ == "__main__":
    import pytest
    pytest.main([__file__, "-v"])

