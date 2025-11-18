#!/usr/bin/env python3
"""
Test script for IMU factors in MASt3R-SLAM.

This script tests the IMU preintegration and factor graph functionality.
"""

import torch
import numpy as np
import time
import logging
from pathlib import Path

# Add the project root to the path
import sys
sys.path.append(str(Path(__file__).parent))

from mast3r_slam.imu_factors import IMUBias, IMUPreintegration, IMUFactorGraph

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def test_imu_bias():
    """Test IMU bias functionality."""
    logger.info("Testing IMU bias...")
    
    device = "cpu"
    bias = IMUBias(device=device)
    
    # Test initial bias
    bias_vector = bias.get_bias_vector()
    assert bias_vector.shape[0] == 6, "Bias vector should be 6D"
    assert torch.all(bias_vector == 0), "Initial bias should be zero"
    
    # Test setting bias
    new_bias = torch.tensor([0.1, 0.2, 0.3, 0.01, 0.02, 0.03], device=device)
    bias.set_bias_vector(new_bias)
    
    updated_bias = bias.get_bias_vector()
    assert torch.allclose(updated_bias, new_bias), "Bias not set correctly"
    
    # Check individual components
    assert torch.allclose(bias.accel_bias, new_bias[:3]), "Accel bias not set correctly"
    assert torch.allclose(bias.gyro_bias, new_bias[3:]), "Gyro bias not set correctly"
    
    logger.info("✓ IMU bias tests passed")


def test_imu_preintegration():
    """Test IMU preintegration functionality."""
    logger.info("Testing IMU preintegration...")
    
    device = "cpu"
    preintegration = IMUPreintegration(device=device)
    
    # Test initial state
    assert torch.allclose(preintegration.delta_R, torch.eye(3)), "Initial rotation should be identity"
    assert torch.allclose(preintegration.delta_v, torch.zeros(3)), "Initial velocity should be zero"
    assert torch.allclose(preintegration.delta_p, torch.zeros(3)), "Initial position should be zero"
    assert preintegration.num_measurements == 0, "Initial measurement count should be zero"
    
    # Test integration with constant acceleration
    dt = 0.01  # 10ms
    accel = torch.tensor([1.0, 0.0, 0.0], device=device)  # 1 m/s² in x direction
    gyro = torch.tensor([0.0, 0.0, 0.1], device=device)   # 0.1 rad/s around z axis
    
    # Integrate multiple measurements
    for i in range(100):  # 1 second of data
        preintegration.integrate_measurement(accel, gyro, dt)
    
    # Check results
    assert preintegration.num_measurements == 100, "Measurement count incorrect"
    
    # Check that position has changed (should have moved in x direction)
    assert preintegration.delta_p[0] > 0, "Should have moved in x direction"
    
    # Check that rotation has changed (should have rotated around z axis)
    assert not torch.allclose(preintegration.delta_R, torch.eye(3)), "Rotation should have changed"
    
    # Test reset
    preintegration.reset()
    assert torch.allclose(preintegration.delta_R, torch.eye(3)), "Reset rotation should be identity"
    assert torch.allclose(preintegration.delta_v, torch.zeros(3)), "Reset velocity should be zero"
    assert torch.allclose(preintegration.delta_p, torch.zeros(3)), "Reset position should be zero"
    assert preintegration.num_measurements == 0, "Reset measurement count should be zero"
    
    logger.info("✓ IMU preintegration tests passed")


def test_imu_factor_graph():
    """Test IMU factor graph functionality."""
    logger.info("Testing IMU factor graph...")
    
    device = "cpu"
    factor_graph = IMUFactorGraph(device=device)
    
    # Test initial state
    stats = factor_graph.get_statistics()
    assert stats['num_preintegrations'] == 0, "Initial preintegration count should be zero"
    assert stats['num_measurements'] == 0, "Initial measurement count should be zero"
    assert stats['use_imu_factors'] == True, "IMU factors should be enabled by default"
    
    # Test adding IMU measurements
    keyframe_i, keyframe_j = 0, 1
    accel = torch.tensor([1.0, 0.0, 0.0], device=device)
    gyro = torch.tensor([0.0, 0.0, 0.1], device=device)
    timestamp = 1.0
    
    factor_graph.add_imu_measurement(keyframe_i, keyframe_j, accel, gyro, timestamp)
    
    # Add more measurements
    for i in range(10):
        factor_graph.add_imu_measurement(keyframe_i, keyframe_j, accel, gyro, timestamp + i * 0.01)
    
    # Test preintegration computation
    preintegration = factor_graph.compute_preintegration(keyframe_i, keyframe_j)
    assert preintegration is not None, "Preintegration should be computed"
    assert preintegration.num_measurements > 0, "Preintegration should have measurements"
    
    # Test IMU factor addition
    pose_i = torch.eye(4, device=device)
    pose_j = torch.eye(4, device=device)
    pose_j[:3, 3] = torch.tensor([0.1, 0.0, 0.0])  # Small translation
    
    residual = factor_graph.add_imu_factor(keyframe_i, keyframe_j, pose_i, pose_j)
    assert residual is not None, "IMU factor should be added"
    assert residual.shape[0] > 0, "Residual should have non-zero dimension"
    
    # Test bias update
    bias_update = torch.tensor([0.01, 0.01, 0.01, 0.001, 0.001, 0.001], device=device)
    factor_graph.update_bias(bias_update)
    
    updated_stats = factor_graph.get_statistics()
    assert not np.allclose(updated_stats['accel_bias'], [0, 0, 0]), "Accel bias should be updated"
    assert not np.allclose(updated_stats['gyro_bias'], [0, 0, 0]), "Gyro bias should be updated"
    
    logger.info("✓ IMU factor graph tests passed")


def test_synthetic_trajectory():
    """Test with synthetic IMU data simulating a trajectory."""
    logger.info("Testing synthetic trajectory...")
    
    device = "cpu"
    factor_graph = IMUFactorGraph(device=device)
    
    # Simulate a circular trajectory
    radius = 5.0  # meters
    angular_velocity = 0.5  # rad/s
    dt = 0.01  # 10ms
    
    keyframe_i, keyframe_j = 0, 1
    timestamps = np.arange(0, 2*np.pi/angular_velocity, dt)
    
    for i, t in enumerate(timestamps):
        # Compute position and velocity for circular motion
        x = radius * np.cos(angular_velocity * t)
        y = radius * np.sin(angular_velocity * t)
        vx = -radius * angular_velocity * np.sin(angular_velocity * t)
        vy = radius * angular_velocity * np.cos(angular_velocity * t)
        
        # Compute acceleration (centripetal)
        ax = -radius * angular_velocity**2 * np.cos(angular_velocity * t)
        ay = -radius * angular_velocity**2 * np.sin(angular_velocity * t)
        
        # Add gravity
        az = -9.81
        
        # Angular velocity (constant around z axis)
        wz = angular_velocity
        
        # Create IMU measurements
        accel = torch.tensor([ax, ay, az], device=device)
        gyro = torch.tensor([0.0, 0.0, wz], device=device)
        
        factor_graph.add_imu_measurement(keyframe_i, keyframe_j, accel, gyro, t)
    
    # Compute preintegration
    preintegration = factor_graph.compute_preintegration(keyframe_i, keyframe_j)
    assert preintegration is not None, "Preintegration should be computed"
    
    # Check that we have significant motion
    assert preintegration.num_measurements > 0, "Should have measurements"
    
    # Check that position has changed (circular motion)
    position_magnitude = torch.norm(preintegration.delta_p)
    assert position_magnitude > 0, "Should have position change"
    
    # Check that rotation has changed (constant angular velocity)
    rotation_diff = torch.norm(preintegration.delta_R - torch.eye(3))
    assert rotation_diff > 0, "Should have rotation change"
    
    logger.info("✓ Synthetic trajectory tests passed")


def test_bias_estimation():
    """Test IMU bias estimation functionality."""
    logger.info("Testing bias estimation...")
    
    device = "cpu"
    factor_graph = IMUFactorGraph(device=device)
    
    # Set some initial bias
    initial_bias = torch.tensor([0.1, 0.05, 0.02, 0.01, 0.005, 0.002], device=device)
    factor_graph.imu_bias.set_bias_vector(initial_bias)
    
    # Add measurements with known bias
    keyframe_i, keyframe_j = 0, 1
    accel = torch.tensor([1.0, 0.0, 0.0], device=device)
    gyro = torch.tensor([0.0, 0.0, 0.1], device=device)
    
    for i in range(50):
        factor_graph.add_imu_measurement(keyframe_i, keyframe_j, accel, gyro, i * 0.01)
    
    # Test bias update
    bias_update = torch.tensor([-0.05, -0.02, -0.01, -0.005, -0.002, -0.001], device=device)
    factor_graph.update_bias(bias_update)
    
    # Check that bias was updated correctly
    updated_bias = factor_graph.imu_bias.get_bias_vector()
    expected_bias = initial_bias + bias_update
    assert torch.allclose(updated_bias, expected_bias, atol=1e-6), "Bias update incorrect"
    
    # Check that preintegrations were recomputed
    preintegration = factor_graph.compute_preintegration(keyframe_i, keyframe_j)
    assert preintegration is not None, "Preintegration should be recomputed after bias update"
    
    logger.info("✓ Bias estimation tests passed")


def main():
    """Run all tests."""
    logger.info("Starting IMU factors tests...")
    
    try:
        test_imu_bias()
        test_imu_preintegration()
        test_imu_factor_graph()
        test_synthetic_trajectory()
        test_bias_estimation()
        
        logger.info("🎉 All IMU factors tests passed!")
        
    except Exception as e:
        logger.error(f"❌ Test failed: {e}")
        raise


if __name__ == "__main__":
    main() 