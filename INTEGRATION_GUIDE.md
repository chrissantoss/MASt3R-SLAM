# IMU Integration Guide for MASt3R-SLAM

This guide explains how to use the IMU integration features in MASt3R-SLAM.

## Overview

The IMU integration system connects IMU sensor data to the SLAM pipeline through pose priors. The system includes:

1. **IMU Data Processing** (`imu_fusion/`): Parsing, calibration, synchronization, and preintegration
2. **Pose Prior Interface** (`mast3r_slam/pose_prior_interface.py`): Manages IMU-based pose priors
3. **IMU-SLAM Integration** (`mast3r_slam/imu_slam_integration.py`): Bridges IMU data to pose priors
4. **Main Pipeline** (`main.py`): Integrates everything together

## Quick Start

### Basic Usage

Run SLAM with IMU data:

```bash
python main.py \
    --dataset <path/to/dataset> \
    --config config/base.yaml \
    --imu-file <path/to/imu_data.csv> \
    --imu-calib <path/to/imu_calibration.npy> \
    --imu-extrinsics <path/to/extrinsics.npz>
```

### Command-Line Arguments

- `--imu-file`: Path to IMU data file (CSV format)
- `--imu-calib`: (Optional) Path to IMU calibration file (.npy)
- `--imu-extrinsics`: (Optional) Path to IMU-camera extrinsics file (.npz)

### Configuration

Enable pose priors in `config/base.yaml`:

```yaml
use_pose_priors: True
pose_priors:
  default_imu_weight: 0.3      # Weight for IMU pose priors (0.0-1.0)
  max_prior_age: 0.1            # Maximum age of pose priors in seconds
  default_uncertainty: 0.1      # Default uncertainty value
```

## Workflow

### 1. Prepare IMU Data

IMU data should be in CSV format with the following columns:
- `timestamp`: Timestamp in seconds
- `accel_x`, `accel_y`, `accel_z`: Accelerometer measurements (m/s²)
- `gyro_x`, `gyro_y`, `gyro_z`: Gyroscope measurements (rad/s)

### 2. Calibrate IMU (Optional but Recommended)

Run the calibration pipeline to estimate IMU biases:

```bash
python -m imu_fusion.calibration_pipeline \
    --imu-file <path/to/imu_data.csv> \
    --output-dir <output/directory>
```

This generates:
- `imu_calibration.npy`: IMU bias estimates
- `extrinsics.npz`: IMU-camera extrinsics

### 3. Run SLAM with IMU

```bash
python main.py \
    --dataset <path/to/dataset> \
    --config config/base.yaml \
    --imu-file <path/to/imu_data.csv> \
    --imu-calib <path/to/imu_calibration.npy> \
    --imu-extrinsics <path/to/extrinsics.npz>
```

## How It Works

### Data Flow

1. **IMU Data Loading**: `IMUSLAMIntegrator` loads and parses IMU data
2. **Calibration**: Applies bias correction and extrinsics transformation
3. **Synchronization**: Matches IMU measurements to camera frame timestamps
4. **Preintegration**: Integrates IMU measurements between consecutive frames
5. **Pose Prior Generation**: Converts preintegrated motion to pose priors
6. **SLAM Integration**: Pose priors are injected into the tracking module
7. **Feedback Loop**: SLAM pose estimates update the IMU integrator state

### Pose Prior Injection

Pose priors are injected before each frame is tracked:

```python
# In main.py tracking loop
if imu_integrator is not None:
    imu_integrator.generate_pose_prior_for_frame(
        i, timestamp, pose_prior_interface
    )

pose_prior = pose_prior_interface.get_pose_prior(timestamp)
tracker.track(frame, pose_prior)
```

### Feedback Loop

When a new keyframe is added, the SLAM pose estimate updates the IMU integrator:

```python
if imu_integrator is not None and add_new_kf:
    current_pose = frame.T_WC
    imu_integrator.update_pose_from_slam(current_pose, timestamp)
```

## Evaluation

### Generate Trajectories

Run SLAM with and without IMU to compare:

**VO-only (baseline):**
```bash
python main.py \
    --dataset <path/to/dataset> \
    --config config/base.yaml \
    --no-viz
```

**VIO (with IMU):**
```bash
python main.py \
    --dataset <path/to/dataset> \
    --config config/base.yaml \
    --imu-file <path/to/imu_data.csv> \
    --no-viz
```

### Evaluate Trajectories

Use the evaluation script to compute ATE and RPE:

```bash
python evaluate_trajectories.py \
    --gt <path/to/ground_truth.txt> \
    --vo <path/to/vo_trajectory.txt> \
    --vio <path/to/vio_trajectory.txt>
```

The script will:
- Compute Absolute Trajectory Error (ATE) for VO and VIO
- Compute Relative Pose Error (RPE) for VO and VIO
- Check if VIO achieves ≥90% ATE reduction compared to VO

## Troubleshooting

### IMU Data Not Loading

- Check that the IMU file path is correct
- Verify the CSV format matches expected columns
- Check file permissions

### No Pose Priors Generated

- Verify `use_pose_priors: True` in config
- Check that IMU timestamps overlap with camera timestamps
- Ensure IMU data is properly synchronized

### Poor Performance

- Calibrate IMU biases
- Check extrinsics calibration
- Adjust `default_imu_weight` in config
- Verify IMU data quality

## File Structure

```
MASt3R-SLAM/
├── imu_fusion/              # IMU data processing
│   ├── imu_parser.py        # Parse IMU logs
│   ├── calibration.py       # IMU calibration
│   ├── extrinsics.py        # IMU-camera extrinsics
│   ├── synchronization.py   # IMU-camera sync
│   └── preintegration.py    # IMU preintegration
├── mast3r_slam/
│   ├── pose_prior_interface.py      # Pose prior management
│   ├── imu_slam_integration.py     # IMU-SLAM bridge
│   └── imu_factors.py              # IMU factors (for factor graph)
├── main.py                  # Main SLAM pipeline
└── evaluate_trajectories.py # Evaluation script
```

## Advanced Usage

### Custom Weighting

Adjust IMU weight based on confidence:

```python
# In imu_slam_integration.py
pose_prior = PosePrior(
    pose=new_pose,
    uncertainty=uncertainty,
    timestamp=frame_timestamp,
    source="imu",
    weight=0.5  # Higher weight for more confident estimates
)
```

### Direct Pose Prior Injection

You can manually add pose priors:

```python
from mast3r_slam.pose_prior_interface import PosePriorInterface

pose_prior_interface = PosePriorInterface(device="cuda")
pose_prior_interface.add_imu_pose_prior(
    pose=my_pose,
    timestamp=my_timestamp,
    uncertainty=my_uncertainty,
    weight=0.3
)
```

## References

- Stage 3 Summary: `STAGE3_SUMMARY.md`
- IMU Fusion README: `imu_fusion/README.md`
- Project Description: `description.md`

