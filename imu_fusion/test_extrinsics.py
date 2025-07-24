#!/usr/bin/env python3
"""
Test script for IMU-camera extrinsic calibration functionality.

This script demonstrates how the IMU data is transformed from the IMU frame
to the camera frame using the extrinsic calibration.
"""

import sys
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Add the parent directory to the path so we can import imu_fusion
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from imu_fusion import parse_imu_log, convert_to_camera_frame, IMUCameraExtrinsics, get_gravity_aligned_data

# Standard output directory structure
OUTPUT_DIRS = {
    'root': 'stage1_outputs',
    'calibration': 'stage1_outputs/calibration',
    'data': 'stage1_outputs/data',
    'plots': 'stage1_outputs/plots',
    'mast3r': 'stage1_outputs/mast3r_integration'
}

def ensure_output_dirs():
    """Ensure all output directories exist."""
    for dir_path in OUTPUT_DIRS.values():
        Path(dir_path).mkdir(exist_ok=True, parents=True)

def test_default_extrinsics():
    """Test with default extrinsic calibration (identity transformation)."""
    print("\n" + "=" * 60)
    print("Testing with Default Extrinsic Calibration (Identity)")
    print("=" * 60)
    
    imu_file = '../IMU_data/GX010021_sensor_combined_0.csv'
    if not os.path.exists(imu_file):
        print(f"⚠️  File not found: {imu_file}")
        return None
    
    # Parse IMU data
    imu_df = parse_imu_log(imu_file)
    if imu_df is None:
        print(f"❌ Failed to parse {imu_file}")
        return None
    
    # Create default extrinsic calibration (identity transformation)
    extrinsics = IMUCameraExtrinsics()
    print(f"Extrinsic calibration: {extrinsics}")
    
    # Transform IMU data to camera frame
    cam_df = convert_to_camera_frame(imu_df, extrinsics)
    
    # Compare IMU and camera frame data (should be identical with identity transformation)
    print("\nComparing IMU and Camera Frame Data (with identity transformation):")
    accel_diff = np.linalg.norm(
        imu_df[['accel_x', 'accel_y', 'accel_z']].values - 
        cam_df[['accel_x', 'accel_y', 'accel_z']].values
    )
    gyro_diff = np.linalg.norm(
        imu_df[['gyro_x', 'gyro_y', 'gyro_z']].values - 
        cam_df[['gyro_x', 'gyro_y', 'gyro_z']].values
    )
    
    print(f"   Accelerometer difference norm: {accel_diff:.6f}")
    print(f"   Gyroscope difference norm: {gyro_diff:.6f}")
    
    if accel_diff < 1e-6 and gyro_diff < 1e-6:
        print("✅ IMU and camera frame data are identical (as expected with identity transformation)")
    else:
        print("❌ IMU and camera frame data differ (unexpected with identity transformation)")
    
    return imu_df, cam_df, extrinsics

def test_custom_extrinsics():
    """Test with custom extrinsic calibration (rotation between IMU and camera)."""
    print("\n" + "=" * 60)
    print("Testing with Custom Extrinsic Calibration (90° rotation around Z)")
    print("=" * 60)
    
    imu_file = '../IMU_data/GX010021_sensor_combined_0.csv'
    if not os.path.exists(imu_file):
        print(f"⚠️  File not found: {imu_file}")
        return None
    
    # Parse IMU data
    imu_df = parse_imu_log(imu_file)
    if imu_df is None:
        print(f"❌ Failed to parse {imu_file}")
        return None
    
    # Create custom extrinsic calibration (90° rotation around Z axis)
    extrinsics = IMUCameraExtrinsics()
    theta = np.pi/2  # 90 degrees
    R_CI = np.array([
        [np.cos(theta), -np.sin(theta), 0],
        [np.sin(theta), np.cos(theta), 0],
        [0, 0, 1]
    ])
    t_CI = np.array([0.1, 0.05, 0.02])  # Small translation offset
    extrinsics.set_calibration(R_CI, t_CI, confidence=0.9)
    print(f"Extrinsic calibration: {extrinsics}")
    print(f"Rotation matrix:\n{R_CI}")
    print(f"Translation vector: {t_CI}")
    
    # Transform IMU data to camera frame
    cam_df = convert_to_camera_frame(imu_df, extrinsics)
    
    # Compare first few rows of IMU and camera frame data
    print("\nIMU Frame Data (first 3 rows):")
    print(imu_df[['timestamp', 'accel_x', 'accel_y', 'accel_z', 'gyro_x', 'gyro_y', 'gyro_z']].head(3))
    
    print("\nCamera Frame Data (first 3 rows):")
    print(cam_df[['timestamp', 'accel_x', 'accel_y', 'accel_z', 'gyro_x', 'gyro_y', 'gyro_z']].head(3))
    
    # Save extrinsic calibration for later use
    extrinsics_path = Path(OUTPUT_DIRS['calibration']) / 'test_extrinsics.npz'
    np.savez(
        extrinsics_path,
        R_CI=extrinsics.R_CI,
        t_CI=extrinsics.t_CI,
        confidence=extrinsics.confidence
    )
    print(f"\nSaved extrinsic calibration to {extrinsics_path}")
    
    # Plot comparison
    plot_comparison(imu_df, cam_df, "90° Z-Rotation Comparison")
    
    return imu_df, cam_df, extrinsics

def test_gravity_alignment():
    """Test gravity alignment for extrinsic calibration."""
    print("\n" + "=" * 60)
    print("Testing Gravity Alignment for Extrinsic Calibration")
    print("=" * 60)
    
    imu_file = '../IMU_data/GX010021_sensor_combined_0.csv'
    if not os.path.exists(imu_file):
        print(f"⚠️  File not found: {imu_file}")
        return None
    
    # Parse IMU data
    imu_df = parse_imu_log(imu_file)
    if imu_df is None:
        print(f"❌ Failed to parse {imu_file}")
        return None
    
    # Estimate gravity direction
    gravity, confidence = get_gravity_aligned_data(imu_df)
    print(f"Estimated gravity direction: {gravity}")
    print(f"Confidence: {confidence:.4f}")
    
    # Create extrinsic calibration with gravity alignment
    extrinsics = IMUCameraExtrinsics()
    
    # Compute rotation to align gravity with -Z axis
    gravity_norm = gravity / np.linalg.norm(gravity)
    z_axis = np.array([0, 0, -1])
    
    # Compute rotation axis and angle
    rotation_axis = np.cross(gravity_norm, z_axis)
    rotation_axis_norm = np.linalg.norm(rotation_axis)
    
    if rotation_axis_norm < 1e-6:
        # Gravity already aligned with -Z
        R_CI = np.eye(3)
    else:
        # Normalize rotation axis
        rotation_axis = rotation_axis / rotation_axis_norm
        
        # Compute rotation angle
        cos_angle = np.dot(gravity_norm, z_axis)
        angle = np.arccos(np.clip(cos_angle, -1.0, 1.0))
        
        # Rodrigues formula to compute rotation matrix
        K = np.array([
            [0, -rotation_axis[2], rotation_axis[1]],
            [rotation_axis[2], 0, -rotation_axis[0]],
            [-rotation_axis[1], rotation_axis[0], 0]
        ])
        R_CI = np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * (K @ K)
    
    # Set extrinsic calibration
    t_CI = np.zeros(3)  # No translation
    extrinsics.set_calibration(R_CI, t_CI, confidence=confidence)
    
    print(f"Gravity-aligned extrinsic calibration: {extrinsics}")
    print(f"Rotation matrix:\n{R_CI}")
    
    # Transform IMU data to camera frame
    cam_df = convert_to_camera_frame(imu_df, extrinsics)
    
    # Save gravity-aligned extrinsic calibration
    extrinsics_path = Path(OUTPUT_DIRS['calibration']) / 'gravity_aligned_extrinsics.npz'
    np.savez(
        extrinsics_path,
        R_CI=extrinsics.R_CI,
        t_CI=extrinsics.t_CI,
        confidence=extrinsics.confidence,
        gravity=gravity
    )
    print(f"\nSaved gravity-aligned extrinsic calibration to {extrinsics_path}")
    
    # Plot comparison
    plot_comparison(imu_df, cam_df, "Gravity-Aligned Comparison")
    
    return imu_df, cam_df, extrinsics, gravity

def plot_comparison(imu_df, cam_df, title="IMU vs Camera Frame"):
    """Plot comparison between IMU and camera frame data."""
    # Ensure output directory exists
    plots_dir = Path(OUTPUT_DIRS['plots'])
    plots_dir.mkdir(exist_ok=True, parents=True)
    
    # Create figure
    fig, axes = plt.subplots(2, 1, figsize=(12, 10))
    
    # Plot accelerometer data
    ax = axes[0]
    ax.plot(imu_df['timestamp'][:1000], imu_df['accel_x'][:1000], 'r-', label='IMU X')
    ax.plot(imu_df['timestamp'][:1000], imu_df['accel_y'][:1000], 'g-', label='IMU Y')
    ax.plot(imu_df['timestamp'][:1000], imu_df['accel_z'][:1000], 'b-', label='IMU Z')
    
    ax.plot(cam_df['timestamp'][:1000], cam_df['accel_x'][:1000], 'r--', label='Camera X')
    ax.plot(cam_df['timestamp'][:1000], cam_df['accel_y'][:1000], 'g--', label='Camera Y')
    ax.plot(cam_df['timestamp'][:1000], cam_df['accel_z'][:1000], 'b--', label='Camera Z')
    
    ax.set_title(f'Accelerometer Data - {title}')
    ax.set_xlabel('Time (s)')
    ax.set_ylabel('Acceleration (m/s²)')
    ax.legend()
    ax.grid(True)
    
    # Plot gyroscope data
    ax = axes[1]
    ax.plot(imu_df['timestamp'][:1000], imu_df['gyro_x'][:1000], 'r-', label='IMU X')
    ax.plot(imu_df['timestamp'][:1000], imu_df['gyro_y'][:1000], 'g-', label='IMU Y')
    ax.plot(imu_df['timestamp'][:1000], imu_df['gyro_z'][:1000], 'b-', label='IMU Z')
    
    ax.plot(cam_df['timestamp'][:1000], cam_df['gyro_x'][:1000], 'r--', label='Camera X')
    ax.plot(cam_df['timestamp'][:1000], cam_df['gyro_y'][:1000], 'g--', label='Camera Y')
    ax.plot(cam_df['timestamp'][:1000], cam_df['gyro_z'][:1000], 'b--', label='Camera Z')
    
    ax.set_title(f'Gyroscope Data - {title}')
    ax.set_xlabel('Time (s)')
    ax.set_ylabel('Angular Velocity (rad/s)')
    ax.legend()
    ax.grid(True)
    
    # Save figure
    safe_title = title.replace(' ', '_').replace('°', 'deg')
    plt.tight_layout()
    plt.savefig(plots_dir / f'extrinsics_{safe_title}.png')
    print(f"Saved comparison plot to {plots_dir / f'extrinsics_{safe_title}.png'}")
    plt.close()

def main():
    """Run all extrinsic calibration tests."""
    # Ensure output directories exist
    ensure_output_dirs()
    
    print("=" * 80)
    print("IMU-Camera Extrinsic Calibration Tests")
    print("=" * 80)
    
    # Test with default extrinsics (identity transformation)
    test_default_extrinsics()
    
    # Test with custom extrinsics (90° rotation around Z)
    test_custom_extrinsics()
    
    # Test with gravity alignment
    test_gravity_alignment()
    
    print("\nAll tests completed. Results saved to the stage1_outputs directory.")

if __name__ == "__main__":
    main() 