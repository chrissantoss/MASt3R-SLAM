#!/usr/bin/env python3
"""
Create Sample Trajectory Files for Testing

This script creates sample VO and VIO trajectory files in TUM format
for testing the evaluation script on macOS where the full SLAM system
cannot run due to lietorch compatibility issues.
"""

import numpy as np
import pathlib
from typing import List, Tuple


def create_sample_trajectory(filename: str, 
                           num_frames: int = 100,
                           noise_level: float = 0.1,
                           drift_factor: float = 0.01) -> None:
    """
    Create a sample trajectory file in TUM format.
    
    Args:
        filename: Output filename
        num_frames: Number of frames in trajectory
        noise_level: Amount of noise to add (higher = more drift)
        drift_factor: Factor for accumulating drift over time
    """
    # Create output directory
    output_dir = pathlib.Path("logs/sample_trajectories")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    filepath = output_dir / filename
    
    # Generate a simple circular trajectory with noise and drift
    timestamps = np.arange(num_frames)
    
    # Base circular trajectory
    radius = 2.0
    angular_velocity = 0.1
    height = 0.5
    
    poses = []
    for i, t in enumerate(timestamps):
        # Base circular motion
        angle = angular_velocity * t
        x = radius * np.cos(angle)
        y = radius * np.sin(angle)
        z = height + 0.1 * np.sin(angle * 2)  # Slight vertical oscillation
        
        # Add noise and drift
        noise_x = noise_level * np.random.randn()
        noise_y = noise_level * np.random.randn()
        noise_z = noise_level * np.random.randn()
        
        # Add accumulating drift
        drift_x = drift_factor * t * np.random.randn()
        drift_y = drift_factor * t * np.random.randn()
        drift_z = drift_factor * t * np.random.randn()
        
        # Final position
        x += noise_x + drift_x
        y += noise_y + drift_y
        z += noise_z + drift_z
        
        # Simple orientation (facing forward)
        qx, qy, qz, qw = 0.0, 0.0, np.sin(angle/2), np.cos(angle/2)
        
        poses.append([t, x, y, z, qx, qy, qz, qw])
    
    # Write to file
    with open(filepath, 'w') as f:
        for pose in poses:
            f.write(f"{pose[0]} {pose[1]:.6f} {pose[2]:.6f} {pose[3]:.6f} "
                   f"{pose[4]:.6f} {pose[5]:.6f} {pose[6]:.6f} {pose[7]:.6f}\n")
    
    print(f"Created sample trajectory: {filepath}")


def create_ground_truth_trajectory(filename: str, num_frames: int = 100) -> None:
    """
    Create a ground truth trajectory file in TUM format.
    
    Args:
        filename: Output filename
        num_frames: Number of frames in trajectory
    """
    # Create output directory
    output_dir = pathlib.Path("logs/sample_trajectories")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    filepath = output_dir / filename
    
    # Generate a clean circular trajectory (ground truth)
    timestamps = np.arange(num_frames)
    
    # Base circular trajectory
    radius = 2.0
    angular_velocity = 0.1
    height = 0.5
    
    poses = []
    for i, t in enumerate(timestamps):
        # Clean circular motion (no noise or drift)
        angle = angular_velocity * t
        x = radius * np.cos(angle)
        y = radius * np.sin(angle)
        z = height + 0.1 * np.sin(angle * 2)  # Slight vertical oscillation
        
        # Simple orientation (facing forward)
        qx, qy, qz, qw = 0.0, 0.0, np.sin(angle/2), np.cos(angle/2)
        
        poses.append([t, x, y, z, qx, qy, qz, qw])
    
    # Write to file
    with open(filepath, 'w') as f:
        for pose in poses:
            f.write(f"{pose[0]} {pose[1]:.6f} {pose[2]:.6f} {pose[3]:.6f} "
                   f"{pose[4]:.6f} {pose[5]:.6f} {pose[6]:.6f} {pose[7]:.6f}\n")
    
    print(f"Created ground truth trajectory: {filepath}")


def main():
    """Create sample trajectory files for testing."""
    print("Creating sample trajectory files for evaluation testing...")
    
    # Set random seed for reproducible results
    np.random.seed(42)
    
    # Create ground truth trajectory
    create_ground_truth_trajectory("ground_truth.txt", num_frames=100)
    
    # Create VO trajectory (more noise and drift)
    create_sample_trajectory("vo_trajectory.txt", 
                           num_frames=100,
                           noise_level=0.2,  # Higher noise
                           drift_factor=0.02)  # More drift
    
    # Create VIO trajectory (less noise and drift - simulating IMU improvement)
    create_sample_trajectory("vio_trajectory.txt", 
                           num_frames=100,
                           noise_level=0.05,  # Lower noise
                           drift_factor=0.005)  # Less drift
    
    print("\nSample trajectories created successfully!")
    print("\nYou can now test the evaluation script with:")
    print("python evaluate_trajectories.py \\")
    print("    --gt logs/sample_trajectories/ground_truth.txt \\")
    print("    --vo logs/sample_trajectories/vo_trajectory.txt \\")
    print("    --vio logs/sample_trajectories/vio_trajectory.txt")


if __name__ == "__main__":
    main() 