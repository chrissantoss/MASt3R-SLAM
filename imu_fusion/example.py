#!/usr/bin/env python3
"""
IMU Fusion Pipeline for MASt3R-SLAM

A streamlined pipeline for processing IMU data and integrating with MASt3R-SLAM:
1. Parse IMU data from various formats
2. Calibrate IMU (estimate biases)
3. Synchronize with camera frames
4. Preintegrate between frames
5. Export in MASt3R-SLAM compatible format

Usage:
    python example.py --imu-file PATH [options]

Options:
    --imu-file PATH             Path to IMU data file
    --output-dir PATH           Path to output directory (default: ./stage1_outputs)
    --calibration-file PATH     Path to calibration file (default: ./stage1_outputs/calibration/imu_calibration.npy)
    --num-frames INT            Number of frames to simulate (default: 10)
    --iterations INT            Number of iterations for calibration (default: 1000)
    --window-size INT           Window size for calibration (default: 200)
    --no-plots                  Disable plotting
    --debug                     Enable debug logging
"""

import os
import sys
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import logging
import traceback
import shutil

# Add parent directory to path if running as script
if __name__ == "__main__":
    sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Import components from imu_fusion
from imu_fusion import (
    parse_imu_log, optimize_imu_parameters, apply_calibration, 
    save_calibration, load_calibration, IMUCameraExtrinsics,
    convert_to_camera_frame, get_gravity_aligned_data,
    synchronize_imu_to_frames, preintegrate_between_frames
)

# Standard output directory structure
OUTPUT_DIRS = {
    'root': 'stage1_outputs',
    'calibration': 'stage1_outputs/calibration',
    'data': 'stage1_outputs/data',
    'plots': 'stage1_outputs/plots',
    'mast3r': 'stage1_outputs/mast3r_integration'
}

class IMUProcessor:
    """IMU data processor for MASt3R-SLAM integration."""
    
    def __init__(self, args, logger):
        """Initialize the processor with command line arguments and logger."""
        self.args = args
        self.logger = logger
        self.results = {}
        
    def run(self):
        """Run the complete IMU processing pipeline."""
        if not self._validate_inputs():
            return False
            
        if not self._process_imu_data():
            return False
            
        self._save_results()
        
        if not self.args.no_plots:
            self._visualize_results()
            
        return True
        
    def _validate_inputs(self):
        """Validate input arguments and files."""
        # Check if IMU file exists
        if not os.path.exists(self.args.imu_file):
            self.logger.error(f"IMU file not found: {self.args.imu_file}")
            return False
        
        # Create standardized output directory structure
        for dir_path in OUTPUT_DIRS.values():
            path = Path(dir_path)
            if not path.exists():
                path.mkdir(exist_ok=True, parents=True)
                self.logger.debug(f"Created directory: {path}")
        
        # Check if calibration file directory exists
        calib_dir = os.path.dirname(self.args.calibration_file)
        if calib_dir and not os.path.exists(calib_dir):
            try:
                os.makedirs(calib_dir, exist_ok=True)
            except Exception as e:
                self.logger.error(f"Failed to create calibration directory: {e}")
                return False
        
        return True
        
    def _process_imu_data(self):
        """Process IMU data through the pipeline."""
        try:
            # Step 1: Parse IMU data
            self.logger.info("Parsing IMU data...")
            imu_df = parse_imu_log(self.args.imu_file)
            if imu_df is None or len(imu_df) == 0:
                self.logger.error(f"Failed to parse IMU data from {self.args.imu_file}")
                return False
            
            self.results['imu_df'] = imu_df
            self.logger.info(f"Parsed {len(imu_df)} measurements ({imu_df['timestamp'].min():.1f}s to {imu_df['timestamp'].max():.1f}s)")
            
            # Step 2: Calibrate IMU
            self.logger.info("Calibrating IMU...")
            if os.path.exists(self.args.calibration_file):
                calibration_params = load_calibration(self.args.calibration_file)
                self.logger.info(f"Loaded calibration from {self.args.calibration_file}")
            else:
                calibration_params = optimize_imu_parameters(
                    imu_df, 
                    iterations=self.args.iterations, 
                    window_size=self.args.window_size
                )
                save_calibration(calibration_params, self.args.calibration_file)
                self.logger.info(f"Estimated and saved calibration parameters")
            
            self.results['calibration_params'] = calibration_params
            
            # Apply calibration
            calibrated_df = apply_calibration(imu_df, calibration_params)
            self.results['calibrated_df'] = calibrated_df
            
            # Step 3: Estimate gravity direction for extrinsic calibration
            self.logger.info("Estimating gravity direction...")
            gravity, confidence = get_gravity_aligned_data(calibrated_df)
            self.results['gravity'] = gravity
            self.results['gravity_confidence'] = confidence
            
            # Create extrinsic calibration
            extrinsics = IMUCameraExtrinsics()
            self.results['extrinsics'] = extrinsics
            
            # Step 4: Generate frame timestamps
            self.logger.info(f"Generating {self.args.num_frames} camera frames...")
            start_time = imu_df['timestamp'].min()
            end_time = imu_df['timestamp'].max()
            frame_timestamps = np.linspace(start_time, end_time, self.args.num_frames)
            self.results['frame_timestamps'] = frame_timestamps
            
            # Step 5: Synchronize IMU with camera frames
            self.logger.info("Synchronizing IMU with camera frames...")
            sync_df = synchronize_imu_to_frames(calibrated_df, frame_timestamps, interpolate=True)
            self.results['sync_df'] = sync_df
            
            # Step 6: Transform to camera frame
            self.logger.info("Transforming to camera frame...")
            camera_frame_df = convert_to_camera_frame(sync_df, extrinsics)
            self.results['camera_frame_df'] = camera_frame_df
            
            # Step 7: Preintegrate between frames
            self.logger.info("Preintegrating between frames...")
            try:
                preintegrated_measurements = preintegrate_between_frames(
                    calibrated_df, 
                    frame_timestamps,
                    use_pypose=True,
                    accel_bias=calibration_params['accelerometer_bias'],
                    gyro_bias=calibration_params['gyroscope_bias']
                )
                self.results['preintegrated_measurements'] = preintegrated_measurements
                self.logger.info(f"Preintegrated {len(preintegrated_measurements)} segments")
            except Exception as e:
                self.logger.error(f"Preintegration failed: {e}")
                if self.args.debug:
                    self.logger.debug(traceback.format_exc())
                self.results['preintegrated_measurements'] = None
            
            return True
            
        except Exception as e:
            self.logger.error(f"Error in IMU processing pipeline: {e}")
            if self.args.debug:
                self.logger.debug(traceback.format_exc())
            return False
    
    def _extract_preintegrated_data(self):
        """Extract and normalize preintegrated measurements."""
        if not self.results.get('preintegrated_measurements'):
            return None
            
        preint_data = {
            'frame_idx': [], 'start_time': [], 'end_time': [], 'delta_time': [],
            'delta_pos_x': [], 'delta_pos_y': [], 'delta_pos_z': [],
            'delta_vel_x': [], 'delta_vel_y': [], 'delta_vel_z': [],
        }
        
        for i, p in enumerate(self.results['preintegrated_measurements']):
            try:
                # Handle different possible structures
                if hasattr(p, 'delta_position') and hasattr(p, 'delta_velocity'):
                    # Extract position and velocity data
                    if isinstance(p.delta_position, np.ndarray) and p.delta_position.ndim > 1:
                        # Multi-dimensional array case
                        pos = p.delta_position[0] if p.delta_position.shape[0] < 100 else p.delta_position.mean(axis=0)
                        vel = p.delta_velocity[0] if p.delta_velocity.shape[0] < 100 else p.delta_velocity.mean(axis=0)
                    else:
                        # Direct conversion case
                        pos = np.array(p.delta_position, dtype=float)
                        vel = np.array(p.delta_velocity, dtype=float)
                        
                    # Ensure correct shape
                    if pos.ndim == 1 and pos.size == 3 and vel.ndim == 1 and vel.size == 3:
                        preint_data['frame_idx'].append(i)
                        preint_data['start_time'].append(self.results['frame_timestamps'][i])
                        preint_data['end_time'].append(self.results['frame_timestamps'][i+1])
                        preint_data['delta_time'].append(self.results['frame_timestamps'][i+1] - self.results['frame_timestamps'][i])
                        preint_data['delta_pos_x'].append(pos[0])
                        preint_data['delta_pos_y'].append(pos[1])
                        preint_data['delta_pos_z'].append(pos[2])
                        preint_data['delta_vel_x'].append(vel[0])
                        preint_data['delta_vel_y'].append(vel[1])
                        preint_data['delta_vel_z'].append(vel[2])
            except Exception as e:
                if self.args.debug:
                    self.logger.debug(f"Could not process measurement {i}: {e}")
        
        if not preint_data['frame_idx']:
            return None
            
        return pd.DataFrame(preint_data)
    
    def _save_results(self):
        """Save processing results to files."""
        data_dir = Path(OUTPUT_DIRS['data'])
        
        # Save key dataframes
        self.results['calibrated_df'].to_csv(data_dir / 'calibrated_imu.csv', index=False)
        self.results['sync_df'].to_csv(data_dir / 'synchronized_imu.csv', index=False)
        self.results['camera_frame_df'].to_csv(data_dir / 'camera_frame_imu.csv', index=False)
        
        # Save extrinsic calibration
        extrinsics_path = Path(OUTPUT_DIRS['calibration']) / 'extrinsics.npz'
        np.savez(
            extrinsics_path,
            R_CI=self.results['extrinsics'].R_CI,
            t_CI=self.results['extrinsics'].t_CI,
            confidence=self.results['extrinsics'].confidence
        )
        self.logger.info(f"Saved extrinsic calibration to {extrinsics_path}")
        
        # Process and save preintegrated data
        preint_df = self._extract_preintegrated_data()
        if preint_df is not None:
            preint_df.to_csv(data_dir / 'preintegrated_data.csv', index=False)
            self._export_to_mast3r_slam(preint_df)
        else:
            self.logger.warning("No valid preintegrated measurements to save")
    
    def _export_to_mast3r_slam(self, preint_df):
        """Export data in MASt3R-SLAM compatible format."""
        mast3r_dir = Path(OUTPUT_DIRS['mast3r'])
        
        # Prepare MASt3R-SLAM format data
        mast3r_data = {
            'timestamp': preint_df['end_time'],
            'delta_pos_x': preint_df['delta_pos_x'],
            'delta_pos_y': preint_df['delta_pos_y'],
            'delta_pos_z': preint_df['delta_pos_z'],
            'delta_vel_x': preint_df['delta_vel_x'],
            'delta_vel_y': preint_df['delta_vel_y'],
            'delta_vel_z': preint_df['delta_vel_z'],
            'confidence': [min(1.0, 1.0 / (dt / 10.0)) for dt in preint_df['delta_time']]
        }
        
        # Save as CSV
        mast3r_df = pd.DataFrame(mast3r_data)
        mast3r_df.to_csv(mast3r_dir / 'imu_preintegrated.csv', index=False)
        
        # Save as numpy array
        mast3r_array = np.column_stack((
            mast3r_df['timestamp'].values,
            mast3r_df['delta_pos_x'].values,
            mast3r_df['delta_pos_y'].values,
            mast3r_df['delta_pos_z'].values,
            mast3r_df['delta_vel_x'].values,
            mast3r_df['delta_vel_y'].values,
            mast3r_df['delta_vel_z'].values,
            mast3r_df['confidence'].values
        ))
        np.save(mast3r_dir / 'imu_preintegrated.npy', mast3r_array)
        
        # Create README
        with open(mast3r_dir / 'README.md', 'w') as f:
            f.write("# MASt3R-SLAM IMU Integration Data\n\n")
            f.write("## Files\n")
            f.write("- `imu_preintegrated.csv`: CSV format with timestamps, deltas, and confidence\n")
            f.write("- `imu_preintegrated.npy`: NumPy array format for direct loading\n\n")
            f.write("## Usage in MASt3R-SLAM config\n")
            f.write("```yaml\n")
            f.write("use_imu: true\n")
            f.write("imu_data_path: path/to/imu_preintegrated.npy\n")
            f.write("```\n\n")
            f.write(f"Generated: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        
        self.logger.info(f"Exported MASt3R-SLAM compatible data to {mast3r_dir}")
    
    def _visualize_results(self):
        """Create visualizations of the processed data."""
        plots_dir = Path(OUTPUT_DIRS['plots'])
        
        try:
            # Plot IMU data (accelerometer and gyroscope)
            self._plot_imu_data(plots_dir / 'imu_data.png')
            
            # Plot preintegrated data if available
            preint_df = self._extract_preintegrated_data()
            if preint_df is not None:
                self._plot_preintegrated_data(preint_df, plots_dir / 'preintegrated_data.png')
        except Exception as e:
            self.logger.error(f"Error in visualization: {e}")
            if self.args.debug:
                self.logger.debug(traceback.format_exc())
    
    def _plot_imu_data(self, output_path):
        """Plot accelerometer and gyroscope data."""
        plt.figure(figsize=(10, 8))
        
        # Plot accelerometer data
        plt.subplot(2, 1, 1)
        self._plot_xyz_data(
            self.results['imu_df']['timestamp'], 
            self.results['imu_df'][['accel_x', 'accel_y', 'accel_z']],
            self.results['calibrated_df']['timestamp'], 
            self.results['calibrated_df'][['accel_x', 'accel_y', 'accel_z']],
            self.results['sync_df']['timestamp'],
            self.results['sync_df'][['accel_x', 'accel_y', 'accel_z']],
            title='Accelerometer Data',
            ylabel='Acceleration (m/s²)'
        )
        
        # Plot gyroscope data
        plt.subplot(2, 1, 2)
        self._plot_xyz_data(
            self.results['imu_df']['timestamp'], 
            self.results['imu_df'][['gyro_x', 'gyro_y', 'gyro_z']],
            self.results['calibrated_df']['timestamp'], 
            self.results['calibrated_df'][['gyro_x', 'gyro_y', 'gyro_z']],
            self.results['sync_df']['timestamp'],
            self.results['sync_df'][['gyro_x', 'gyro_y', 'gyro_z']],
            title='Gyroscope Data',
            ylabel='Angular Velocity (rad/s)'
        )
        
        plt.tight_layout()
        plt.savefig(output_path)
        self.logger.info(f"Saved IMU data plot to {output_path}")
    
    def _plot_xyz_data(self, raw_time, raw_data, cal_time, cal_data, sync_time, sync_data, title, ylabel):
        """Helper function to plot XYZ data with raw, calibrated, and synchronized values."""
        # Plot raw data
        plt.plot(raw_time, raw_data.iloc[:, 0], 'r-', alpha=0.3, label='Raw X')
        plt.plot(raw_time, raw_data.iloc[:, 1], 'g-', alpha=0.3, label='Raw Y')
        plt.plot(raw_time, raw_data.iloc[:, 2], 'b-', alpha=0.3, label='Raw Z')
        
        # Plot calibrated data
        plt.plot(cal_time, cal_data.iloc[:, 0], 'r--', alpha=0.7, label='Cal X')
        plt.plot(cal_time, cal_data.iloc[:, 1], 'g--', alpha=0.7, label='Cal Y')
        plt.plot(cal_time, cal_data.iloc[:, 2], 'b--', alpha=0.7, label='Cal Z')
        
        # Plot synchronized points
        plt.scatter(sync_time, sync_data.iloc[:, 0], color='r', marker='o', s=30, label='Frame X')
        plt.scatter(sync_time, sync_data.iloc[:, 1], color='g', marker='o', s=30, label='Frame Y')
        plt.scatter(sync_time, sync_data.iloc[:, 2], color='b', marker='o', s=30, label='Frame Z')
        
        plt.title(title)
        plt.xlabel('Time (s)')
        plt.ylabel(ylabel)
        plt.legend(loc='upper right', ncol=3, fontsize=8)
        plt.grid(True, alpha=0.3)
    
    def _plot_preintegrated_data(self, preint_df, output_path):
        """Plot preintegrated position and velocity deltas."""
        if len(preint_df) == 0:
            return
            
        plt.figure(figsize=(10, 8))
        
        # Convert to numpy arrays for plotting
        positions = preint_df[['delta_pos_x', 'delta_pos_y', 'delta_pos_z']].values
        velocities = preint_df[['delta_vel_x', 'delta_vel_y', 'delta_vel_z']].values
        
        # Plot position deltas
        plt.subplot(2, 1, 1)
        plt.plot(range(len(positions)), positions[:, 0], 'r-', label='X')
        plt.plot(range(len(positions)), positions[:, 1], 'g-', label='Y')
        plt.plot(range(len(positions)), positions[:, 2], 'b-', label='Z')
        plt.title('Preintegrated Position Deltas')
        plt.xlabel('Frame Pair')
        plt.ylabel('Position Delta (m)')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # Plot velocity deltas
        plt.subplot(2, 1, 2)
        plt.plot(range(len(velocities)), velocities[:, 0], 'r-', label='X')
        plt.plot(range(len(velocities)), velocities[:, 1], 'g-', label='Y')
        plt.plot(range(len(velocities)), velocities[:, 2], 'b-', label='Z')
        plt.title('Preintegrated Velocity Deltas')
        plt.xlabel('Frame Pair')
        plt.ylabel('Velocity Delta (m/s)')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(output_path)
        self.logger.info(f"Saved preintegrated data plot to {output_path}")

def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="IMU Fusion Pipeline")
    
    parser.add_argument('--imu-file', type=str, 
                       default="../IMU_data/GX010021_sensor_combined_0.csv",
                       help="Path to IMU data file")
    
    parser.add_argument('--output-dir', type=str, default=OUTPUT_DIRS['root'],
                       help="Path to output directory")
    
    parser.add_argument('--calibration-file', type=str, 
                       default=os.path.join(OUTPUT_DIRS['calibration'], "imu_calibration.npy"),
                       help="Path to calibration file")
    
    parser.add_argument('--num-frames', type=int, default=10,
                       help="Number of frames to simulate")
    
    parser.add_argument('--iterations', type=int, default=1000,
                       help="Number of iterations for calibration")
    
    parser.add_argument('--window-size', type=int, default=200,
                       help="Window size for calibration")
    
    parser.add_argument('--no-plots', action='store_true',
                       help="Disable plotting")
    
    parser.add_argument('--debug', action='store_true',
                       help="Enable debug logging")
    
    parser.add_argument('--clean', action='store_true',
                       help="Clean output directory before running")
    
    return parser.parse_args()

def setup_logging(debug=False):
    """Set up logging with appropriate level."""
    log_level = logging.DEBUG if debug else logging.INFO
    log_format = '%(asctime)s - %(levelname)s - %(message)s' if debug else '%(message)s'
    
    logging.basicConfig(
        level=log_level,
        format=log_format,
        datefmt='%H:%M:%S'
    )
    return logging.getLogger("imu_fusion")

def clean_output_directories():
    """Clean output directories if they exist."""
    for dir_path in OUTPUT_DIRS.values():
        path = Path(dir_path)
        if path.exists():
            shutil.rmtree(path)
            print(f"Cleaned directory: {path}")
    
    # Recreate root directory
    Path(OUTPUT_DIRS['root']).mkdir(exist_ok=True)

def main():
    """Main entry point."""
    # Parse command line arguments
    args = parse_arguments()
    
    # Clean output directories if requested
    if args.clean:
        clean_output_directories()
    
    # Set up logging
    logger = setup_logging(args.debug)
    
    # Print header
    logger.info("IMU Fusion Pipeline for MASt3R-SLAM")
    logger.info("=" * 40)
    
    # Create and run processor
    processor = IMUProcessor(args, logger)
    success = processor.run()
    
    if success:
        logger.info("=" * 40)
        logger.info("Pipeline completed successfully")
        return 0
    else:
        logger.error("=" * 40)
        logger.error("Pipeline failed")
        return 1

if __name__ == "__main__":
    sys.exit(main()) 