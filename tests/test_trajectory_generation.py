"""
Tests for trajectory generation utilities
"""

import sys
import numpy as np
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from create_sample_trajectories import (
    create_sample_trajectory,
    create_ground_truth_trajectory
)


class TestTrajectoryGeneration:
    """Test suite for trajectory generation"""
    
    def test_create_ground_truth_trajectory(self):
        """Test creating ground truth trajectory"""
        import tempfile
        import os
        
        with tempfile.TemporaryDirectory() as tmpdir:
            filename = os.path.join(tmpdir, "gt.txt")
            create_ground_truth_trajectory(filename, num_frames=10)
            
            # Check file exists
            assert os.path.exists(filename)
            
            # Check file content
            with open(filename, 'r') as f:
                lines = f.readlines()
                assert len(lines) == 10
                
                # Check format: timestamp tx ty tz qx qy qz qw
                first_line = lines[0].strip().split()
                assert len(first_line) == 8
    
    def test_create_sample_trajectory(self):
        """Test creating sample trajectory"""
        import tempfile
        import os
        
        with tempfile.TemporaryDirectory() as tmpdir:
            filename = os.path.join(tmpdir, "traj.txt")
            create_sample_trajectory(filename, num_frames=10)
            
            # Check file exists
            assert os.path.exists(filename)
            
            # Check file content
            with open(filename, 'r') as f:
                lines = f.readlines()
                assert len(lines) == 10
                
                # Check format
                first_line = lines[0].strip().split()
                assert len(first_line) == 8
    
    def test_trajectory_format(self):
        """Test trajectory file format"""
        import tempfile
        import os
        
        with tempfile.TemporaryDirectory() as tmpdir:
            filename = os.path.join(tmpdir, "test.txt")
            create_ground_truth_trajectory(filename, num_frames=5)
            
            with open(filename, 'r') as f:
                for line in f:
                    parts = line.strip().split()
                    assert len(parts) == 8
                    
                    # Check all parts are numeric
                    for part in parts:
                        try:
                            float(part)
                        except ValueError:
                            assert False, f"Non-numeric value: {part}"


if __name__ == "__main__":
    import pytest
    pytest.main([__file__, "-v"])

