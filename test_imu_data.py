#!/usr/bin/env python3
"""
Test script for IMU data files in the IMU_data folder.
Tests both the sensor combined data and GPS position data.
"""

import sys
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# Add the parent directory to the path so we can import imu_fusion
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from imu_fusion import parse_imu_log

def test_sensor_combined():
    """Test parsing the sensor combined data file."""
    print("\n" + "=" * 60)
    print("Testing IMU Sensor Combined Data")
    print("=" * 60)
    
    imu_file = 'IMU_data/GX010021_sensor_combined_0.csv'
    if not os.path.exists(imu_file):
        print(f"⚠️  File not found: {imu_file}")
        return None
    
    df = parse_imu_log(imu_file)
    if df is None:
        print(f"❌ Failed to parse {imu_file}")
        return None
    
    print(f"✅ Successfully parsed {imu_file}")
    print(f"   Shape: {df.shape}")
    print(f"   Duration: {df['timestamp'].max():.1f} seconds")
    print(f"   Data rate: {(len(df) - 1) / df['timestamp'].max():.1f} Hz")
    print("\nAccelerometer Statistics (m/s²):")
    print(f"   X range: [{df['accel_x'].min():.2f}, {df['accel_x'].max():.2f}]")
    print(f"   Y range: [{df['accel_y'].min():.2f}, {df['accel_y'].max():.2f}]")
    print(f"   Z range: [{df['accel_z'].min():.2f}, {df['accel_z'].max():.2f}]")
    print("\nGyroscope Statistics (rad/s):")
    print(f"   X range: [{df['gyro_x'].min():.4f}, {df['gyro_x'].max():.4f}]")
    print(f"   Y range: [{df['gyro_y'].min():.4f}, {df['gyro_y'].max():.4f}]")
    print(f"   Z range: [{df['gyro_z'].min():.4f}, {df['gyro_z'].max():.4f}]")
    
    return df

def test_gps_position():
    """Test parsing the GPS position data file."""
    print("\n" + "=" * 60)
    print("Testing GPS Position Data")
    print("=" * 60)
    
    gps_file = 'IMU_data/GX010021_vehicle_gps_position_0.csv'
    if not os.path.exists(gps_file):
        print(f"⚠️  File not found: {gps_file}")
        return None
    
    # Try to read directly with pandas since it's not an IMU file
    try:
        df = pd.read_csv(gps_file)
        print(f"✅ Successfully parsed {gps_file}")
        print(f"   Shape: {df.shape}")
        print(f"   Columns: {list(df.columns)}")
        
        # Extract key GPS data
        if all(col in df.columns for col in ['timestamp', 'latitude_deg', 'longitude_deg', 'altitude_msl_m']):
            # Convert timestamps to match IMU data
            first_timestamp = df['timestamp'].iloc[0]
            df['timestamp'] = (df['timestamp'] - first_timestamp) / 1e6
            
            print(f"\nGPS Data Summary:")
            print(f"   Duration: {df['timestamp'].max():.1f} seconds")
            print(f"   Data rate: {(len(df) - 1) / df['timestamp'].max():.1f} Hz")
            print(f"   Latitude range: [{df['latitude_deg'].min():.6f}, {df['latitude_deg'].max():.6f}]")
            print(f"   Longitude range: [{df['longitude_deg'].min():.6f}, {df['longitude_deg'].max():.6f}]")
            print(f"   Altitude range: [{df['altitude_msl_m'].min():.2f}, {df['altitude_msl_m'].max():.2f}] m")
            
            # Check if velocity data is available
            if 'vel_m_s' in df.columns:
                print(f"   Velocity range: [{df['vel_m_s'].min():.2f}, {df['vel_m_s'].max():.2f}] m/s")
        else:
            print("   Missing expected GPS columns")
        
        return df
    except Exception as e:
        print(f"❌ Failed to parse {gps_file}: {e}")
        return None

def plot_data(imu_df, gps_df):
    """Generate plots of the IMU and GPS data."""
    if imu_df is None or gps_df is None:
        print("Cannot generate plots: missing data")
        return
    
    print("\n" + "=" * 60)
    print("Generating Data Plots")
    print("=" * 60)
    
    # Create output directory
    output_dir = Path('plots')
    output_dir.mkdir(exist_ok=True)
    
    # Plot accelerometer data
    plt.figure(figsize=(12, 6))
    plt.plot(imu_df['timestamp'], imu_df['accel_x'], label='X')
    plt.plot(imu_df['timestamp'], imu_df['accel_y'], label='Y')
    plt.plot(imu_df['timestamp'], imu_df['accel_z'], label='Z')
    plt.title('Accelerometer Data')
    plt.xlabel('Time (s)')
    plt.ylabel('Acceleration (m/s²)')
    plt.legend()
    plt.grid(True)
    plt.savefig(output_dir / 'accelerometer.png')
    print(f"✅ Saved accelerometer plot to {output_dir / 'accelerometer.png'}")
    
    # Plot gyroscope data
    plt.figure(figsize=(12, 6))
    plt.plot(imu_df['timestamp'], imu_df['gyro_x'], label='X')
    plt.plot(imu_df['timestamp'], imu_df['gyro_y'], label='Y')
    plt.plot(imu_df['timestamp'], imu_df['gyro_z'], label='Z')
    plt.title('Gyroscope Data')
    plt.xlabel('Time (s)')
    plt.ylabel('Angular Velocity (rad/s)')
    plt.legend()
    plt.grid(True)
    plt.savefig(output_dir / 'gyroscope.png')
    print(f"✅ Saved gyroscope plot to {output_dir / 'gyroscope.png'}")
    
    # Plot GPS trajectory
    plt.figure(figsize=(10, 8))
    plt.plot(gps_df['longitude_deg'], gps_df['latitude_deg'], 'b-')
    plt.scatter(gps_df['longitude_deg'].iloc[0], gps_df['latitude_deg'].iloc[0], 
                color='green', s=100, label='Start')
    plt.scatter(gps_df['longitude_deg'].iloc[-1], gps_df['latitude_deg'].iloc[-1], 
                color='red', s=100, label='End')
    plt.title('GPS Trajectory')
    plt.xlabel('Longitude (deg)')
    plt.ylabel('Latitude (deg)')
    plt.legend()
    plt.grid(True)
    plt.axis('equal')
    plt.savefig(output_dir / 'gps_trajectory.png')
    print(f"✅ Saved GPS trajectory plot to {output_dir / 'gps_trajectory.png'}")
    
    # Plot GPS altitude
    plt.figure(figsize=(12, 6))
    plt.plot(gps_df['timestamp'], gps_df['altitude_msl_m'])
    plt.title('GPS Altitude')
    plt.xlabel('Time (s)')
    plt.ylabel('Altitude (m)')
    plt.grid(True)
    plt.savefig(output_dir / 'gps_altitude.png')
    print(f"✅ Saved GPS altitude plot to {output_dir / 'gps_altitude.png'}")
    
    print("\nAll plots saved to the 'plots' directory")

def check_timestamp_alignment(imu_df, gps_df):
    """Check if IMU and GPS timestamps are aligned."""
    if imu_df is None or gps_df is None:
        return
    
    print("\n" + "=" * 60)
    print("Checking Timestamp Alignment")
    print("=" * 60)
    
    imu_start = imu_df['timestamp'].min()
    imu_end = imu_df['timestamp'].max()
    gps_start = gps_df['timestamp'].min()
    gps_end = gps_df['timestamp'].max()
    
    print(f"IMU time range: {imu_start:.3f} to {imu_end:.3f} seconds")
    print(f"GPS time range: {gps_start:.3f} to {gps_end:.3f} seconds")
    
    overlap_start = max(imu_start, gps_start)
    overlap_end = min(imu_end, gps_end)
    
    if overlap_end > overlap_start:
        overlap_duration = overlap_end - overlap_start
        print(f"✅ Data timestamps overlap for {overlap_duration:.3f} seconds")
        print(f"   Overlap range: {overlap_start:.3f} to {overlap_end:.3f} seconds")
    else:
        print("❌ No timestamp overlap between IMU and GPS data")

if __name__ == "__main__":
    imu_df = test_sensor_combined()
    gps_df = test_gps_position()
    check_timestamp_alignment(imu_df, gps_df)
    plot_data(imu_df, gps_df)
    
    print("\n" + "=" * 60)
    print("Testing complete!")
    print("=" * 60) 