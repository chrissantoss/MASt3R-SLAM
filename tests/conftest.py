"""
Pytest configuration and fixtures
"""

import pytest
import torch
import numpy as np
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))


@pytest.fixture
def device():
    """Fixture for device (CPU for testing)"""
    return "cpu"


@pytest.fixture
def sample_pose():
    """Fixture for sample pose"""
    import lietorch
    return lietorch.Sim3.Identity(1, device="cpu")


@pytest.fixture
def sample_timestamps():
    """Fixture for sample timestamps"""
    return [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]


@pytest.fixture
def temp_dir(tmp_path):
    """Fixture for temporary directory"""
    return tmp_path

