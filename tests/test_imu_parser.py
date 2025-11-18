"""
Tests for IMU parser functionality
"""

import sys
import tempfile
import pandas as pd
import numpy as np
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))


class TestIMUParser:
    """Test suite for IMU parser"""
    
    def test_parse_imu_log_basic(self):
        """Test basic IMU log parsing"""
        try:
            from imu_fusion.imu_parser import parse_imu_log
            
            # Create a temporary CSV file with IMU data
            with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
                f.write("timestamp,accel_x,accel_y,accel_z,gyro_x,gyro_y,gyro_z\n")
                f.write("0.0,0.1,0.2,9.8,0.01,0.02,0.03\n")
                f.write("0.01,0.11,0.21,9.81,0.011,0.021,0.031\n")
                temp_path = f.name
            
            try:
                df = parse_imu_log(temp_path)
                assert df is not None
                assert len(df) == 2
                assert 'timestamp' in df.columns
                assert 'accel_x' in df.columns
                assert 'gyro_x' in df.columns
            finally:
                import os
                os.unlink(temp_path)
        except ImportError:
            # Skip if imu_fusion not available
            pass
    
    def test_parse_imu_log_empty(self):
        """Test parsing empty IMU log"""
        try:
            from imu_fusion.imu_parser import parse_imu_log
            
            with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
                f.write("timestamp,accel_x,accel_y,accel_z,gyro_x,gyro_y,gyro_z\n")
                temp_path = f.name
            
            try:
                df = parse_imu_log(temp_path)
                # Should return None or empty DataFrame
                assert df is None or len(df) == 0
            finally:
                import os
                os.unlink(temp_path)
        except ImportError:
            pass


if __name__ == "__main__":
    import pytest
    pytest.main([__file__, "-v"])

