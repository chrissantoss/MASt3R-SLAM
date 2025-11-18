# IMU Fusion Module

This module provides components for integrating IMU data with MASt3R-SLAM to reduce pose drift.

## Overview

The IMU fusion module consists of several components:

1. **IMU Preprocessing** (Stage 1)
   - Parsing IMU logs
   - Data synchronization with camera frames
   - IMU preintegration

2. **Calibration** (Stage 2)
   - IMU intrinsic calibration (bias, scale factors)
   - Camera intrinsic calibration
   - IMU-Camera extrinsic calibration
   - Time synchronization verification

3. **Sensor Fusion** (Stage 3, to be implemented)
   - EKF-based fusion of IMU and visual data
   - Integration with MASt3R-SLAM

## Usage

### Calibration Pipeline

The calibration pipeline can be run end-to-end or step-by-step:

```python
from imu_fusion.calibration_pipeline import CalibrationPipeline

# Initialize pipeline
pipeline = CalibrationPipeline(output_dir="calibration_results")

# Run full pipeline
results = pipeline.run_full_pipeline(
    imu_file="path/to/imu_data.csv",
    camera_images_dir="path/to/checkerboard_images",
    checkerboard_size=(9, 6),
    visualize=True
)

# Or run individual steps
pipeline.calibrate_camera("path/to/checkerboard_images")
imu_df = parse_imu_log("path/to/imu_data.csv")
pipeline.calibrate_imu(imu_df)
```

### Command-line Interface

The calibration pipeline can also be run from the command line:

```bash
python -m imu_fusion.calibration_pipeline \
    --imu-file path/to/imu_data.csv \
    --camera-dir path/to/checkerboard_images \
    --output-dir calibration_results
```

## Module Components

### IMU Parser (`imu_parser.py`)

Parses IMU data from various formats and provides utilities for data preprocessing.

```python
from imu_fusion import parse_imu_log

# Parse IMU data
imu_df = parse_imu_log("path/to/imu_data.csv")
```

### Camera Calibration (`camera_calibration.py`)

Handles camera intrinsic calibration using checkerboard patterns.

```python
from imu_fusion.camera_calibration import CameraCalibration

# Initialize calibration
calib = CameraCalibration()

# Calibrate from images
calib.calibrate_from_images(["image1.jpg", "image2.jpg"], checkerboard_size=(9, 6))

# Save/load calibration
calib.save_calibration("camera_intrinsics.npz")
calib.load_calibration("camera_intrinsics.npz")
```

### IMU Calibration (`calibration.py`)

Provides functions for calibrating IMU parameters.

```python
from imu_fusion.calibration import optimize_imu_parameters, apply_calibration

# Calibrate IMU
params = optimize_imu_parameters(imu_df)

# Apply calibration
calibrated_df = apply_calibration(imu_df, params)
```

### Extrinsic Calibration (`extrinsics.py`)

Handles the spatial relationship between IMU and camera.

```python
from imu_fusion.extrinsics import IMUCameraExtrinsics

# Initialize extrinsics
extrinsics = IMUCameraExtrinsics()

# Estimate calibration
extrinsics.estimate_calibration(imu_data, cam_poses)

# Transform IMU data to camera frame
cam_data = extrinsics.transform_imu_to_camera(imu_data)
```

### Synchronization (`synchronization.py`)

Handles time synchronization between IMU and camera.

```python
from imu_fusion.synchronization import synchronize_imu_to_frames, estimate_time_offset

# Synchronize IMU data to camera frames
sync_df = synchronize_imu_to_frames(imu_df, frame_timestamps)

# Estimate time offset
offset = estimate_time_offset(imu_df, frame_timestamps, motion_data)
```

## Directory Structure

```
imu_fusion/
├── __init__.py              # Module initialization
├── imu_parser.py            # IMU data parsing
├── calibration.py           # IMU intrinsic calibration
├── camera_calibration.py    # Camera intrinsic calibration
├── extrinsics.py            # IMU-Camera extrinsic calibration
├── synchronization.py       # Time synchronization
├── calibration_pipeline.py  # End-to-end calibration pipeline
├── preintegration.py        # IMU preintegration
└── README.md                # This file
```

## Output Structure

The calibration pipeline creates the following directory structure:

```
output_dir/
├── calibration/
│   ├── camera_intrinsics.npz    # Camera calibration parameters
│   ├── imu_calibration.npy      # IMU calibration parameters
│   ├── extrinsics.npz           # IMU-Camera extrinsic calibration
│   ├── time_sync.json           # Time synchronization results
│   └── calibration_summary.json # Summary of all calibration results
└── plots/
    ├── camera_calibration/      # Camera calibration visualizations
    ├── imu_calibration.png      # IMU calibration visualization
    ├── extrinsics.png           # Extrinsic calibration visualization
    └── time_offset_correlation.png # Time synchronization visualization
```

## Next Steps

After calibration is complete, the next step is to implement the sensor fusion algorithm (EKF) and integrate it with MASt3R-SLAM.
# Mast3r-SLAM-IMU-Implementation
