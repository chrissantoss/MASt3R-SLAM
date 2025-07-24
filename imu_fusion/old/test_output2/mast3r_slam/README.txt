MASt3R-SLAM IMU Integration Data
===============================

This directory contains preintegrated IMU data in formats compatible with MASt3R-SLAM:

1. imu_preintegrated.csv - CSV format with columns:
   - timestamp: Time of frame in seconds
   - delta_pos_x/y/z: Position change since last frame (meters)
   - delta_vel_x/y/z: Velocity change since last frame (m/s)
   - confidence: Confidence value for the measurement (0-1)

2. imu_preintegrated.npy - NumPy array format with same data

To use with MASt3R-SLAM:
1. Copy these files to your MASt3R-SLAM project
2. In your configuration, set:
   use_imu: true
   imu_data_path: path/to/imu_preintegrated.npy

Generated on: 2025-07-23 14:39:56
