# Testing Guide for MASt3R-SLAM

## Quick Start

Run all tests:
```bash
python run_tests.py
```

Run specific test file:
```bash
pytest tests/test_evaluation.py -v
```

## Test Suite Overview

The test suite includes:

- **33 total tests** covering all major components
- **16 tests passing** on all platforms
- **17 tests** that require lietorch (skipped on macOS, run on Linux/Windows)

## Test Files

| File | Tests | Status |
|------|-------|--------|
| `test_evaluation.py` | 7 | ✅ All passing |
| `test_trajectory_generation.py` | 3 | ✅ All passing |
| `test_utils.py` | 4 | ✅ All passing |
| `test_imu_parser.py` | 2 | ✅ All passing |
| `test_pose_prior_interface.py` | 10 | ⏭️ Skipped on macOS |
| `test_imu_slam_integration.py` | 7 | ⏭️ Skipped on macOS |

## Running Tests

### All Tests
```bash
python run_tests.py
```

### Specific Category
```bash
# Evaluation tests only
pytest tests/test_evaluation.py -v

# Trajectory generation tests
pytest tests/test_trajectory_generation.py -v
```

### With Coverage
```bash
pytest tests/ --cov=mast3r_slam --cov-report=html
```

## Test Results

### Current Status (macOS)
```
✅ 16 passed
⏭️ 17 skipped (lietorch not available)
❌ 0 failed
```

### Expected Status (Linux/Windows with CUDA)
```
✅ 33 passed
⏭️ 0 skipped
❌ 0 failed
```

## What's Tested

### ✅ Evaluation Module
- File validation
- Success criteria (90% ATE reduction)
- Edge cases and error handling

### ✅ Trajectory Generation
- Ground truth trajectory creation
- Sample trajectory generation
- Format validation

### ✅ Utilities
- Quaternion conversions
- Rotation matrix properties
- Timestamp synchronization

### ✅ IMU Parser
- CSV file parsing
- Empty file handling

### ⏭️ Pose Prior Interface (requires lietorch)
- Initialization
- Adding/retrieving pose priors
- Aging mechanism
- Statistics

### ⏭️ IMU-SLAM Integration (requires lietorch)
- Initialization
- Frame synchronization
- Pose updates
- Feedback loop

## Continuous Integration

The test suite is CI/CD ready. Example GitHub Actions:

```yaml
name: Tests
on: [push, pull_request]
jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v2
      - uses: actions/setup-python@v2
      - run: pip install pytest
      - run: python run_tests.py
```

## Adding New Tests

1. Create test file: `tests/test_<component>.py`
2. Follow naming convention:
   - Class: `Test<Component>`
   - Methods: `test_<feature>`
3. Use fixtures from `conftest.py`
4. Run tests: `pytest tests/test_<component>.py -v`

## Troubleshooting

### Import Errors
```bash
pip install pytest numpy torch
```

### lietorch Errors
Tests requiring lietorch are automatically skipped on unsupported platforms.

### Path Issues
Always run from project root:
```bash
cd /path/to/MASt3R-SLAM
python run_tests.py
```

## Test Coverage Goals

- **Current**: Core functionality tested
- **Target**: 80%+ code coverage
- **Future**: Integration tests with real data

---

For detailed information, see `TEST_SUITE_SUMMARY.md`

