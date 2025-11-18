"""
Calibration Pipeline Module

This module integrates all calibration steps into a single pipeline:
1. Camera intrinsic calibration
2. IMU intrinsic calibration
3. IMU-Camera extrinsic calibration
4. Time synchronization verification

The pipeline can be run end-to-end or step-by-step.
"""

import os
import numpy as np
import pandas as pd
import logging
import json
import matplotlib.pyplot as plt
from typing import Dict, List, Tuple, Optional, Any, Union
from pathlib import Path

# Import calibration modules
from .camera_calibration import CameraCalibration, find_checkerboard_images
from .calibration import optimize_imu_parameters, apply_calibration, save_calibration, load_calibration
from .extrinsics import IMUCameraExtrinsics
from .synchronization import estimate_time_offset, verify_synchronization, apply_time_offset
from .imu_parser import parse_imu_log

logger = logging.getLogger(__name__)

class CalibrationPipeline:
    """
    Pipeline for calibrating IMU and camera sensors.
    """
    
    def __init__(self, output_dir: str = "stage2_outputs"):
        """
        Initialize the calibration pipeline.
        
        Args:
            output_dir: Directory to store calibration outputs
        """
        self.output_dir = output_dir
        self.calibration_dir = os.path.join(output_dir, "calibration")
        self.plots_dir = os.path.join(output_dir, "plots")
        
        # Create output directories
        os.makedirs(self.calibration_dir, exist_ok=True)
        os.makedirs(self.plots_dir, exist_ok=True)
        
        # Initialize calibration components
        self.camera_calibration = CameraCalibration()
        self.imu_extrinsics = IMUCameraExtrinsics()
        
        # Calibration results
        self.imu_calibration_params = None
        self.time_offset = 0.0
        self.sync_quality = None
        
        logger.info(f"Initialized calibration pipeline with output directory: {output_dir}")
    
    def calibrate_camera(self, 
                       image_dir: str, 
                       checkerboard_size: Tuple[int, int] = (9, 6),
                       square_size: float = 1.0,
                       visualize: bool = True) -> bool:
        """
        Calibrate camera intrinsics using checkerboard images.
        
        Args:
            image_dir: Directory containing checkerboard images
            checkerboard_size: Size of the checkerboard (width, height) in inner corners
            square_size: Size of the checkerboard squares in arbitrary units
            visualize: Whether to visualize the calibration results
        
        Returns:
            True if calibration was successful, False otherwise
        """
        logger.info(f"Starting camera calibration using images from: {image_dir}")
        
        # Find checkerboard images
        image_paths = find_checkerboard_images(image_dir)
        if not image_paths:
            logger.error(f"No images found in {image_dir}")
            return False
        
        # Calibrate camera
        vis_dir = os.path.join(self.plots_dir, "camera_calibration") if visualize else None
        success = self.camera_calibration.calibrate_from_images(
            image_paths, 
            checkerboard_size=checkerboard_size,
            square_size=square_size,
            visualize=visualize,
            output_dir=vis_dir
        )
        
        if success:
            # Save calibration
            calib_path = os.path.join(self.calibration_dir, "camera_intrinsics.npz")
            self.camera_calibration.save_calibration(calib_path)
            
            # Visualize calibration on a sample image if available
            if visualize and image_paths:
                vis_path = os.path.join(self.plots_dir, "camera_undistort.png")
                self.camera_calibration.visualize_calibration(image_paths[0], vis_path)
        
        return success
    
    def load_camera_calibration(self, filepath: str) -> bool:
        """
        Load camera calibration from a file.
        
        Args:
            filepath: Path to the camera calibration file
        
        Returns:
            True if loading was successful, False otherwise
        """
        return self.camera_calibration.load_calibration(filepath)
    
    def calibrate_imu(self, 
                    imu_df: pd.DataFrame, 
                    static_period: bool = True,
                    iterations: int = 5000,
                    visualize: bool = True) -> Dict[str, np.ndarray]:
        """
        Calibrate IMU intrinsics.
        
        Args:
            imu_df: DataFrame with IMU data
            static_period: Whether to use a static period for initial calibration
            iterations: Number of optimization iterations
            visualize: Whether to visualize the calibration results
        
        Returns:
            Dictionary with calibration parameters
        """
        logger.info("Starting IMU calibration")
        
        # Optimize IMU parameters
        self.imu_calibration_params = optimize_imu_parameters(
            imu_df, 
            iterations=iterations
        )
        
        # Apply calibration
        calibrated_imu_df = apply_calibration(imu_df, self.imu_calibration_params)
        
        # Save calibration
        calib_path = os.path.join(self.calibration_dir, "imu_calibration.npy")
        save_calibration(self.imu_calibration_params, calib_path)
        
        # Visualize calibration results
        if visualize:
            self._visualize_imu_calibration(imu_df, calibrated_imu_df)
        
        return self.imu_calibration_params
    
    def load_imu_calibration(self, filepath: str) -> Dict[str, np.ndarray]:
        """
        Load IMU calibration from a file.
        
        Args:
            filepath: Path to the IMU calibration file
        
        Returns:
            Dictionary with calibration parameters
        """
        self.imu_calibration_params = load_calibration(filepath)
        return self.imu_calibration_params
    
    def calibrate_extrinsics(self, 
                           imu_data: Dict[str, np.ndarray],
                           cam_poses: np.ndarray,
                           visualize: bool = True) -> bool:
        """
        Calibrate IMU-camera extrinsics.
        
        Args:
            imu_data: Dictionary with IMU measurements and derived orientations
            cam_poses: Array of camera poses (Nx4x4 homogeneous transformation matrices)
            visualize: Whether to visualize the calibration results
        
        Returns:
            True if calibration was successful, False otherwise
        """
        logger.info("Starting IMU-camera extrinsic calibration")
        
        # Estimate extrinsic calibration
        success = self.imu_extrinsics.estimate_calibration(imu_data, cam_poses)
        
        if success:
            # Save calibration
            calib_path = os.path.join(self.calibration_dir, "extrinsics.npz")
            np.savez(calib_path, 
                    R_CI=self.imu_extrinsics.R_CI,
                    t_CI=self.imu_extrinsics.t_CI,
                    confidence=self.imu_extrinsics.confidence,
                    is_calibrated=self.imu_extrinsics.is_calibrated)
            
            # Visualize calibration
            if visualize:
                self._visualize_extrinsics()
        
        return success
    
    def load_extrinsics(self, filepath: str) -> bool:
        """
        Load extrinsic calibration from a file.
        
        Args:
            filepath: Path to the extrinsic calibration file
        
        Returns:
            True if loading was successful, False otherwise
        """
        try:
            data = np.load(filepath)
            self.imu_extrinsics.set_calibration(
                data['R_CI'], 
                data['t_CI'], 
                confidence=float(data['confidence'])
            )
            return True
        except Exception as e:
            logger.error(f"Failed to load extrinsic calibration: {e}")
            return False
    
    def estimate_time_sync(self, 
                         imu_df: pd.DataFrame,
                         frame_timestamps: np.ndarray,
                         motion_data: Optional[np.ndarray] = None,
                         visualize: bool = True) -> float:
        """
        Estimate and verify time synchronization.
        
        Args:
            imu_df: DataFrame with IMU data
            frame_timestamps: Array of camera frame timestamps
            motion_data: Optional array of camera motion estimates
            visualize: Whether to visualize the synchronization results
        
        Returns:
            Estimated time offset
        """
        logger.info("Estimating time synchronization")
        
        # Estimate time offset
        self.time_offset = estimate_time_offset(
            imu_df, 
            frame_timestamps, 
            motion_data=motion_data,
            visualize=visualize
        )
        
        # Verify synchronization
        self.sync_quality = verify_synchronization(
            imu_df, 
            frame_timestamps, 
            motion_data=motion_data,
            time_offset=self.time_offset
        )
        
        # Save time offset
        sync_path = os.path.join(self.calibration_dir, "time_sync.json")
        with open(sync_path, 'w') as f:
            json.dump({
                'time_offset': float(self.time_offset),
                'sync_quality': {k: float(v) if isinstance(v, np.ndarray) else v 
                               for k, v in self.sync_quality.items()}
            }, f, indent=2)
        
        return self.time_offset
    
    def run_full_pipeline(self, 
                        imu_file: str,
                        camera_images_dir: str,
                        camera_intrinsics_file: Optional[str] = None, 
                        cam_poses: Optional[np.ndarray] = None,
                        motion_data: Optional[np.ndarray] = None,
                        frame_timestamps: Optional[np.ndarray] = None,
                        checkerboard_size: Tuple[int, int] = (9, 6),
                        visualize: bool = True) -> Dict[str, Any]:
        """
        Run the full calibration pipeline.
        
        Args:
            imu_file: Path to the IMU log file
            camera_images_dir: Directory containing camera images for calibration
            cam_poses: Optional array of camera poses for extrinsic calibration
            motion_data: Optional array of camera motion estimates for time sync
            frame_timestamps: Optional array of frame timestamps
            checkerboard_size: Size of the checkerboard for camera calibration
            visualize: Whether to visualize calibration results
        
        Returns:
            Dictionary with calibration results
        """
        logger.info("Running full calibration pipeline")
        
        # Step 1: Parse IMU data
        imu_df = parse_imu_log(imu_file)
        if imu_df is None:
            logger.error(f"Failed to parse IMU data from {imu_file}")
            return {}
        
        # Step 2: Camera intrinsic calibration 
        camera_success = False 
        
        # Step 2.1: Load pre-calibrated camera intrinsics if they're provided 
        if camera_intrinsics_file: 
            logger.info(f"Loading pre-calibrated camera intrinsics from {camera_intrinsics_file}")
            camera_success = self.load_camera_calibration(camera_intrinsics_file)

        elif camera_images_dir:
            camera_success = self.calibrate_camera(
                camera_images_dir, 
                checkerboard_size=checkerboard_size, 
                visualize=visualize
            )
        
        else:
            logger.warning("No camera images directory provided, skipping camera calibration")
        
        if not camera_success:
            logger.warning("Camera calibration failed, continuing with other steps")
        
        # Step 3: IMU intrinsic calibration
        imu_params = self.calibrate_imu(imu_df, visualize=visualize)
        
        # Apply IMU calibration
        calibrated_imu_df = apply_calibration(imu_df, imu_params)
        
        # Step 4: Extrinsic calibration (if camera poses are provided)
        extrinsics_success = False
        if cam_poses is not None:
            if camera_success:
                # Prepare IMU data for extrinsic calibration
                imu_data = {
                    'accel': calibrated_imu_df[['accel_x', 'accel_y', 'accel_z']].values,
                    'gyro': calibrated_imu_df[['gyro_x', 'gyro_y', 'gyro_z']].values,
                    'orientations': [np.eye(3) for _ in range(len(calibrated_imu_df))]  # Placeholder
                }
                
                extrinsics_success = self.calibrate_extrinsics(imu_data, cam_poses, visualize=visualize)
            else:
                logger.warning("Camera calibration not available but cam_poses provided. Using default camera model for extrinsics.")
                # You could implement a fallback approach here using a default camera model
        else:
            logger.info("No camera poses provided, skipping extrinsic calibration")
        
        # Step 5: Time synchronization (if frame timestamps are provided)
        if frame_timestamps is not None:
            self.estimate_time_sync(
                calibrated_imu_df, 
                frame_timestamps, 
                motion_data=motion_data,
                visualize=visualize
            )
        else:
            logger.warning("No frame timestamps provided, skipping time synchronization")
        
        # Collect and return results
        results = {
            'camera_calibration': self.camera_calibration.get_calibration_dict() if camera_success else None,
            'imu_calibration': self.imu_calibration_params,
            'extrinsics': self.imu_extrinsics.to_dict() if extrinsics_success else None,
            'time_sync': {
                'time_offset': self.time_offset,
                'sync_quality': self.sync_quality
            } if frame_timestamps is not None else None
        }
        
        # Save summary
        summary_path = os.path.join(self.calibration_dir, "calibration_summary.json")
        with open(summary_path, 'w') as f:
            # Convert numpy arrays to lists for JSON serialization
            json_results = {}
            for key, value in results.items():
                if value is None:
                    json_results[key] = None
                    continue
                
                if isinstance(value, dict):
                    json_results[key] = {}
                    for k, v in value.items():
                        if isinstance(v, np.ndarray):
                            json_results[key][k] = v.tolist()
                        else:
                            json_results[key][k] = v
                else:
                    json_results[key] = value
            
            json.dump(json_results, f, indent=2)
        
        logger.info(f"Calibration pipeline completed, results saved to {self.calibration_dir}")
        
        return results
    
    def _visualize_imu_calibration(self, 
                                 original_df: pd.DataFrame, 
                                 calibrated_df: pd.DataFrame) -> None:
        """
        Visualize IMU calibration results.
        
        Args:
            original_df: Original IMU data
            calibrated_df: Calibrated IMU data
        """
        # Create figure
        fig, axes = plt.subplots(2, 1, figsize=(12, 10))
        
        # Plot accelerometer data
        ax = axes[0]
        ax.plot(original_df['timestamp'], original_df['accel_x'], 'r-', alpha=0.5, label='Original X')
        ax.plot(original_df['timestamp'], original_df['accel_y'], 'g-', alpha=0.5, label='Original Y')
        ax.plot(original_df['timestamp'], original_df['accel_z'], 'b-', alpha=0.5, label='Original Z')
        
        ax.plot(calibrated_df['timestamp'], calibrated_df['accel_x'], 'r-', label='Calibrated X')
        ax.plot(calibrated_df['timestamp'], calibrated_df['accel_y'], 'g-', label='Calibrated Y')
        ax.plot(calibrated_df['timestamp'], calibrated_df['accel_z'], 'b-', label='Calibrated Z')
        
        ax.set_title('Accelerometer Calibration')
        ax.set_xlabel('Time (s)')
        ax.set_ylabel('Acceleration (m/s²)')
        ax.legend()
        ax.grid(True)
        
        # Plot gyroscope data
        ax = axes[1]
        ax.plot(original_df['timestamp'], original_df['gyro_x'], 'r-', alpha=0.5, label='Original X')
        ax.plot(original_df['timestamp'], original_df['gyro_y'], 'g-', alpha=0.5, label='Original Y')
        ax.plot(original_df['timestamp'], original_df['gyro_z'], 'b-', alpha=0.5, label='Original Z')
        
        ax.plot(calibrated_df['timestamp'], calibrated_df['gyro_x'], 'r-', label='Calibrated X')
        ax.plot(calibrated_df['timestamp'], calibrated_df['gyro_y'], 'g-', label='Calibrated Y')
        ax.plot(calibrated_df['timestamp'], calibrated_df['gyro_z'], 'b-', label='Calibrated Z')
        
        ax.set_title('Gyroscope Calibration')
        ax.set_xlabel('Time (s)')
        ax.set_ylabel('Angular Velocity (rad/s)')
        ax.legend()
        ax.grid(True)
        
        # Save figure
        plt.tight_layout()
        plt.savefig(os.path.join(self.plots_dir, 'imu_calibration.png'))
        plt.close()
        
        logger.info(f"Saved IMU calibration visualization to {os.path.join(self.plots_dir, 'imu_calibration.png')}")
    
    def _visualize_extrinsics(self) -> None:
        """Visualize the extrinsic calibration."""
        # Create figure
        fig = plt.figure(figsize=(10, 8))
        ax = fig.add_subplot(111, projection='3d')
        
        # Draw IMU frame
        origin = np.zeros(3)
        x_axis = np.array([1, 0, 0])
        y_axis = np.array([0, 1, 0])
        z_axis = np.array([0, 0, 1])
        
        ax.quiver(origin[0], origin[1], origin[2], x_axis[0], x_axis[1], x_axis[2], color='r', label='IMU X')
        ax.quiver(origin[0], origin[1], origin[2], y_axis[0], y_axis[1], y_axis[2], color='g', label='IMU Y')
        ax.quiver(origin[0], origin[1], origin[2], z_axis[0], z_axis[1], z_axis[2], color='b', label='IMU Z')
        
        # Draw camera frame
        R_CI = self.imu_extrinsics.R_CI
        t_CI = self.imu_extrinsics.t_CI
        
        cam_origin = t_CI
        cam_x = cam_origin + R_CI @ x_axis
        cam_y = cam_origin + R_CI @ y_axis
        cam_z = cam_origin + R_CI @ z_axis
        
        ax.quiver(cam_origin[0], cam_origin[1], cam_origin[2], 
                cam_x[0]-cam_origin[0], cam_x[1]-cam_origin[1], cam_x[2]-cam_origin[2], 
                color='darkred', label='Camera X')
        ax.quiver(cam_origin[0], cam_origin[1], cam_origin[2], 
                cam_y[0]-cam_origin[0], cam_y[1]-cam_origin[1], cam_y[2]-cam_origin[2], 
                color='darkgreen', label='Camera Y')
        ax.quiver(cam_origin[0], cam_origin[1], cam_origin[2], 
                cam_z[0]-cam_origin[0], cam_z[1]-cam_origin[1], cam_z[2]-cam_origin[2], 
                color='darkblue', label='Camera Z')
        
        # Connect origins
        ax.plot([origin[0], cam_origin[0]], [origin[1], cam_origin[1]], [origin[2], cam_origin[2]], 
              'k--', label='Translation')
        
        # Set labels and title
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_zlabel('Z')
        ax.set_title('IMU-Camera Extrinsic Calibration')
        
        # Set equal aspect ratio
        ax.set_box_aspect([1, 1, 1])
        
        # Add legend
        ax.legend()
        
        # Save figure
        plt.tight_layout()
        plt.savefig(os.path.join(self.plots_dir, 'extrinsics.png'))
        plt.close()
        
        logger.info(f"Saved extrinsic calibration visualization to {os.path.join(self.plots_dir, 'extrinsics.png')}")

def main():
    """Run the calibration pipeline as a standalone script."""
    import argparse
    
    parser = argparse.ArgumentParser(description='IMU-Camera Calibration Pipeline')
    parser.add_argument('--imu-file', type=str, required=True, help='Path to IMU log file')
    parser.add_argument('--camera-dir', type=str, required=False, help='Optional path to directory with camera images')
    parser.add_argument('--camera-intrinsics-file', type=str, required=False, help='Optional Path to pre-calibrated camera intrinsics file')
    parser.add_argument('--output-dir', type=str, default='stage2_outputs', help='Output directory')
    parser.add_argument('--checkerboard-width', type=int, default=9, help='Checkerboard width (inner corners)')
    parser.add_argument('--checkerboard-height', type=int, default=6, help='Checkerboard height (inner corners)')
    parser.add_argument('--no-visualize', action='store_true', help='Disable visualization')
    
    args = parser.parse_args()
    
    # Configure logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # Run pipeline
    pipeline = CalibrationPipeline(output_dir=args.output_dir)
    pipeline.run_full_pipeline(
        imu_file=args.imu_file,
        camera_images_dir=args.camera_dir,
        camera_intrinsics_file=args.camera_intrinsics_file,  # Match the parameter name
        checkerboard_size=(args.checkerboard_width, args.checkerboard_height),
        visualize=not args.no_visualize 
    )

if __name__ == '__main__':
    main() 