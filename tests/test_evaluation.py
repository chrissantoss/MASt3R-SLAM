"""
Tests for trajectory evaluation script
"""

import sys
import subprocess
import tempfile
import pathlib
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from evaluate_trajectories import (
    validate_file_path,
    check_success,
    compute_metrics,
    print_results
)


class TestEvaluation:
    """Test suite for evaluation functions"""
    
    def test_validate_file_path_nonexistent(self):
        """Test file validation with non-existent file"""
        result = validate_file_path("/nonexistent/file.txt", "Test")
        assert result is False
    
    def test_validate_file_path_existent(self):
        """Test file validation with existing file"""
        # Create a temporary file
        with tempfile.NamedTemporaryFile(mode='w', delete=False) as f:
            f.write("test content\n")
            temp_path = f.name
        
        try:
            result = validate_file_path(temp_path, "Test")
            assert result is True
        finally:
            pathlib.Path(temp_path).unlink()
    
    def test_check_success_90_percent_reduction(self):
        """Test success check with 90% ATE reduction"""
        ate_vo = 1.0
        ate_vio = 0.05  # 95% reduction
        
        result = check_success(ate_vo, ate_vio)
        assert result is True
    
    def test_check_success_exactly_90_percent(self):
        """Test success check with exactly 90% ATE reduction"""
        ate_vo = 1.0
        ate_vio = 0.1  # Exactly 90% reduction
        
        result = check_success(ate_vo, ate_vio)
        assert result is True
    
    def test_check_success_less_than_90_percent(self):
        """Test success check with less than 90% ATE reduction"""
        ate_vo = 1.0
        ate_vio = 0.15  # Only 85% reduction
        
        result = check_success(ate_vo, ate_vio)
        assert result is False
    
    def test_check_success_no_reduction(self):
        """Test success check with no reduction"""
        ate_vo = 1.0
        ate_vio = 1.0  # No reduction
        
        result = check_success(ate_vo, ate_vio)
        assert result is False
    
    def test_check_success_vio_worse(self):
        """Test success check when VIO is worse than VO"""
        ate_vo = 1.0
        ate_vio = 2.0  # VIO is worse
        
        result = check_success(ate_vo, ate_vio)
        assert result is False


if __name__ == "__main__":
    import pytest
    pytest.main([__file__, "-v"])

