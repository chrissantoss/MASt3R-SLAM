"""
Camera Intrinsic Calibration Module

This module provides functions for calibrating camera intrinsics using a checkerboard pattern.
It handles:
- Checkerboard detection in images
- Camera intrinsic parameter estimation
- Distortion coefficient estimation
- Validation and visualization of calibration results
"""

import numpy as np
import cv2
import glob
import logging
import os
from typing import Dict, List, Tuple, Optional, Any
import matplotlib.pyplot as plt
from pathlib import Path

logger = logging.getLogger(__name__)

class CameraCalibration:
    """
    Handles camera intrinsic calibration using a checkerboard pattern.
    """
    
    def __init__(self):
        """Initialize the camera calibration parameters."""
        # Camera matrix (3x3)
        self.camera_matrix = None
        
        # Distortion coefficients (5x1)
        self.dist_coeffs = None
        
        # Calibration flags
        self.is_calibrated = False
        
        # Calibration quality metrics
        self.reprojection_error = None
        self.confidence = 0.0
    
    def calibrate_from_images(self, 
                             image_paths: List[str], 
                             checkerboard_size: Tuple[int, int] = (9, 6),
                             square_size: float = 1.0,
                             visualize: bool = False,
                             output_dir: Optional[str] = None) -> bool:
        """
        Calibrate camera from a set of checkerboard images.
        
        Args:
            image_paths: List of paths to checkerboard images
            checkerboard_size: Size of the checkerboard (width, height) in inner corners
            square_size: Size of the checkerboard squares in arbitrary units
            visualize: Whether to visualize the detected corners
            output_dir: Directory to save visualization results
        
        Returns:
            True if calibration was successful, False otherwise
        """
        # Prepare object points (3D points in real world space)
        objp = np.zeros((checkerboard_size[0] * checkerboard_size[1], 3), np.float32)
        objp[:, :2] = np.mgrid[0:checkerboard_size[0], 0:checkerboard_size[1]].T.reshape(-1, 2)
        objp *= square_size  # Scale to actual size
        
        # Arrays to store object points and image points
        objpoints = []  # 3D points in real world space
        imgpoints = []  # 2D points in image plane
        
        # Create output directory if needed
        if visualize and output_dir:
            os.makedirs(output_dir, exist_ok=True)
        
        # Process each image
        successful_images = 0
        for img_path in image_paths:
            try:
                # Read image
                img = cv2.imread(img_path)
                if img is None:
                    logger.warning(f"Failed to read image: {img_path}")
                    continue
                
                gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                
                # Find checkerboard corners
                ret, corners = cv2.findChessboardCorners(gray, checkerboard_size, None)
                
                if ret:
                    # Refine corner detection
                    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
                    corners2 = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
                    
                    # Add to our collections
                    objpoints.append(objp)
                    imgpoints.append(corners2)
                    successful_images += 1
                    
                    # Visualize corners if requested
                    if visualize:
                        cv2.drawChessboardCorners(img, checkerboard_size, corners2, ret)
                        
                        if output_dir:
                            base_name = os.path.basename(img_path)
                            output_path = os.path.join(output_dir, f"corners_{base_name}")
                            cv2.imwrite(output_path, img)
                            logger.info(f"Saved corner visualization to {output_path}")
                else:
                    logger.warning(f"No checkerboard found in {img_path}")
                    
            except Exception as e:
                logger.error(f"Error processing {img_path}: {e}")
        
        # Check if we have enough images
        if successful_images < 3:
            logger.error(f"Not enough images with detected checkerboards. Found {successful_images}, need at least 3.")
            return False
        
        logger.info(f"Successfully detected checkerboard in {successful_images} images")
        
        # Perform camera calibration
        try:
            if len(gray.shape) == 2:
                img_size = (gray.shape[1], gray.shape[0])
            else:
                img_size = (gray.shape[1], gray.shape[0])
                
            ret, mtx, dist, rvecs, tvecs = cv2.calibrateCamera(
                objpoints, imgpoints, img_size, None, None
            )
            
            # Store calibration results
            self.camera_matrix = mtx
            self.dist_coeffs = dist
            self.is_calibrated = True
            
            # Calculate reprojection error
            mean_error = 0
            for i in range(len(objpoints)):
                imgpoints2, _ = cv2.projectPoints(objpoints[i], rvecs[i], tvecs[i], mtx, dist)
                error = cv2.norm(imgpoints[i], imgpoints2, cv2.NORM_L2) / len(imgpoints2)
                mean_error += error
            
            self.reprojection_error = mean_error / len(objpoints)
            
            # Calculate confidence based on reprojection error
            # Lower error = higher confidence
            self.confidence = max(0.0, min(1.0, 1.0 - self.reprojection_error / 5.0))
            
            logger.info(f"Camera calibration successful")
            logger.info(f"Reprojection error: {self.reprojection_error:.4f}")
            logger.info(f"Confidence: {self.confidence:.2f}")
            logger.info(f"Camera matrix:\n{self.camera_matrix}")
            logger.info(f"Distortion coefficients: {self.dist_coeffs.ravel()}")
            
            return True
            
        except Exception as e:
            logger.error(f"Calibration failed: {e}")
            return False
    
    def undistort_image(self, image: np.ndarray) -> np.ndarray:
        """
        Undistort an image using the calibration parameters.
        
        Args:
            image: Input image to undistort
        
        Returns:
            Undistorted image
        """
        if not self.is_calibrated:
            logger.warning("Camera is not calibrated, cannot undistort image")
            return image
        
        return cv2.undistort(image, self.camera_matrix, self.dist_coeffs)
    
    def save_calibration(self, filepath: str) -> bool:
        """
        Save calibration parameters to a file.
        
        Args:
            filepath: Path to save the calibration parameters
        
        Returns:
            True if successful, False otherwise
        """
        if not self.is_calibrated:
            logger.warning("Camera is not calibrated, nothing to save")
            return False
        
        try:
            # Create directory if it doesn't exist
            os.makedirs(os.path.dirname(filepath), exist_ok=True)
            
            # Save calibration parameters
            np.savez(filepath,
                    camera_matrix=self.camera_matrix,
                    dist_coeffs=self.dist_coeffs,
                    reprojection_error=self.reprojection_error,
                    confidence=self.confidence)
            
            logger.info(f"Saved camera calibration to {filepath}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to save calibration: {e}")
            return False
    
    def load_calibration(self, filepath: str) -> bool:
        """
        Load calibration parameters from a file.
        
        Args:
            filepath: Path to the calibration parameters file
        
        Returns:
            True if successful, False otherwise
        """
        try:
            data = np.load(filepath)
            
            self.camera_matrix = data['camera_matrix']
            self.dist_coeffs = data['dist_coeffs']
            self.reprojection_error = data['reprojection_error'].item()
            self.confidence = data['confidence'].item()
            self.is_calibrated = True
            
            logger.info(f"Loaded camera calibration from {filepath}")
            logger.info(f"Reprojection error: {self.reprojection_error:.4f}")
            logger.info(f"Confidence: {self.confidence:.2f}")
            
            return True
            
        except Exception as e:
            logger.error(f"Failed to load calibration: {e}")
            return False
    
    def visualize_calibration(self, 
                             image_path: str, 
                             output_path: Optional[str] = None) -> Optional[np.ndarray]:
        """
        Visualize the calibration results by undistorting an image.
        
        Args:
            image_path: Path to an image to undistort
            output_path: Path to save the visualization
        
        Returns:
            Visualization image or None if failed
        """
        if not self.is_calibrated:
            logger.warning("Camera is not calibrated, cannot visualize")
            return None
        
        try:
            # Read image
            img = cv2.imread(image_path)
            if img is None:
                logger.warning(f"Failed to read image: {image_path}")
                return None
            
            # Undistort image
            undistorted = self.undistort_image(img)
            
            # Create visualization
            h, w = img.shape[:2]
            vis = np.hstack((img, undistorted))
            
            # Add text
            font = cv2.FONT_HERSHEY_SIMPLEX
            cv2.putText(vis, "Original", (10, 30), font, 1, (0, 255, 0), 2)
            cv2.putText(vis, "Undistorted", (w + 10, 30), font, 1, (0, 255, 0), 2)
            
            # Save if requested
            if output_path:
                os.makedirs(os.path.dirname(output_path), exist_ok=True)
                cv2.imwrite(output_path, vis)
                logger.info(f"Saved calibration visualization to {output_path}")
            
            return vis
            
        except Exception as e:
            logger.error(f"Failed to visualize calibration: {e}")
            return None
    
    def get_calibration_dict(self) -> Dict[str, Any]:
        """
        Get calibration parameters as a dictionary.
        
        Returns:
            Dictionary with calibration parameters
        """
        if not self.is_calibrated:
            logger.warning("Camera is not calibrated")
            return {
                'is_calibrated': False
            }
        
        return {
            'is_calibrated': True,
            'camera_matrix': self.camera_matrix.tolist(),
            'dist_coeffs': self.dist_coeffs.ravel().tolist(),
            'reprojection_error': float(self.reprojection_error),
            'confidence': float(self.confidence)
        }

def find_checkerboard_images(directory: str, pattern: str = "*.jpg") -> List[str]:
    """
    Find all potential checkerboard images in a directory.
    
    Args:
        directory: Directory to search
        pattern: File pattern to match
    
    Returns:
        List of image paths
    """
    search_pattern = os.path.join(directory, pattern)
    image_paths = glob.glob(search_pattern)
    
    if not image_paths:
        # Try other common formats
        for ext in ["*.png", "*.jpeg", "*.bmp"]:
            search_pattern = os.path.join(directory, ext)
            image_paths.extend(glob.glob(search_pattern))
    
    logger.info(f"Found {len(image_paths)} potential checkerboard images in {directory}")
    return image_paths 