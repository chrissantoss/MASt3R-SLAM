#!/usr/bin/env python3
"""
Test runner for MASt3R-SLAM test suite

This script runs all tests and provides a summary report.
"""

import sys
import subprocess
import pathlib
from pathlib import Path


def main():
    """Run all tests"""
    project_root = Path(__file__).parent
    
    print("=" * 70)
    print("MASt3R-SLAM Test Suite")
    print("=" * 70)
    print()
    
    # Check if pytest is available
    try:
        import pytest
    except ImportError:
        print("❌ pytest is not installed. Installing...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "pytest"])
        import pytest
    
    # Run tests
    print("Running tests...")
    print()
    
    # Change to project root
    import os
    os.chdir(project_root)
    
    # Run pytest
    exit_code = pytest.main([
        "tests/",
        "-v",
        "--tb=short",
        "--color=yes"
    ])
    
    print()
    print("=" * 70)
    if exit_code == 0:
        print("✅ All tests passed!")
    else:
        print(f"❌ Some tests failed (exit code: {exit_code})")
    print("=" * 70)
    
    return exit_code


if __name__ == "__main__":
    sys.exit(main())

