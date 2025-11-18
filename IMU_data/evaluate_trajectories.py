#!/usr/bin/env python3
"""
Trajectory Evaluation Script for MASt3R-SLAM

This script computes ATE (Absolute Trajectory Error) and RPE (Relative Pose Error)
metrics for VO and VIO trajectories compared to ground truth, and checks for
90% ATE reduction success criteria.

Requirements:
- evo package: pip install evo --upgrade
- Ground truth trajectory file
- VO trajectory file  
- VIO trajectory file

File format expected (TUM format):
timestamp tx ty tz qx qy qz qw
"""

import subprocess
import re
import argparse
import sys
from pathlib import Path
from typing import Optional, Tuple


def run_evo_ape(gt_path: str, est_path: str) -> Optional[float]:
    """
    Run evo_ape and return RMSE ATE.
    
    Args:
        gt_path: Path to ground truth trajectory file
        est_path: Path to estimated trajectory file
        
    Returns:
        RMSE ATE value in meters, or None if computation failed
    """
    try:
        result = subprocess.run(
            ["evo_ape", "tum", gt_path, est_path, "-a"],
            capture_output=True, text=True, check=True
        )
        print(f"ATE computation for {est_path}:")
        print(result.stdout)
        
        # Extract RMSE value from output
        match = re.search(r"rmse\s*=\s*([0-9.]+)", result.stdout, re.IGNORECASE)
        if match:
            return float(match.group(1))
        else:
            print(f"Warning: Could not extract RMSE from ATE output for {est_path}")
            return None
            
    except subprocess.CalledProcessError as e:
        print(f"Error running evo_ape for {est_path}: {e}")
        print(f"stderr: {e.stderr}")
        return None
    except FileNotFoundError:
        print("Error: evo_ape command not found. Please install evo package:")
        print("pip install evo --upgrade")
        return None


def run_evo_rpe(gt_path: str, est_path: str) -> Optional[float]:
    """
    Run evo_rpe and return RMSE RPE.
    
    Args:
        gt_path: Path to ground truth trajectory file
        est_path: Path to estimated trajectory file
        
    Returns:
        RMSE RPE value in meters, or None if computation failed
    """
    try:
        result = subprocess.run(
            ["evo_rpe", "tum", gt_path, est_path, "-a", "--delta", "1"],
            capture_output=True, text=True, check=True
        )
        print(f"RPE computation for {est_path}:")
        print(result.stdout)
        
        # Extract RMSE value from output
        match = re.search(r"rmse\s*=\s*([0-9.]+)", result.stdout, re.IGNORECASE)
        if match:
            return float(match.group(1))
        else:
            print(f"Warning: Could not extract RMSE from RPE output for {est_path}")
            return None
            
    except subprocess.CalledProcessError as e:
        print(f"Error running evo_rpe for {est_path}: {e}")
        print(f"stderr: {e.stderr}")
        return None
    except FileNotFoundError:
        print("Error: evo_rpe command not found. Please install evo package:")
        print("pip install evo --upgrade")
        return None


def check_success(ate_vo: float, ate_vio: float) -> bool:
    """
    Check if VIO achieves 90% ATE reduction compared to VO.
    
    Args:
        ate_vo: ATE for VO trajectory (meters)
        ate_vio: ATE for VIO trajectory (meters)
        
    Returns:
        True if VIO ATE is at least 90% lower than VO ATE
    """
    return ate_vio <= 0.1 * ate_vo


def validate_file_path(file_path: str, description: str) -> bool:
    """
    Validate that a file exists and is readable.
    
    Args:
        file_path: Path to the file
        description: Description of the file for error messages
        
    Returns:
        True if file exists and is readable
    """
    path = Path(file_path)
    if not path.exists():
        print(f"Error: {description} file not found: {file_path}")
        return False
    if not path.is_file():
        print(f"Error: {description} path is not a file: {file_path}")
        return False
    if not path.stat().st_size > 0:
        print(f"Error: {description} file is empty: {file_path}")
        return False
    return True


def compute_metrics(gt_path: str, vo_path: str, vio_path: str) -> Tuple[Optional[float], Optional[float], Optional[float], Optional[float]]:
    """
    Compute ATE and RPE metrics for both VO and VIO trajectories.
    
    Args:
        gt_path: Path to ground truth trajectory file
        vo_path: Path to VO trajectory file
        vio_path: Path to VIO trajectory file
        
    Returns:
        Tuple of (ate_vo, ate_vio, rpe_vo, rpe_vio) values
    """
    print("=" * 60)
    print("COMPUTING TRAJECTORY EVALUATION METRICS")
    print("=" * 60)
    
    # Validate input files
    if not validate_file_path(gt_path, "Ground truth"):
        return None, None, None, None
    if not validate_file_path(vo_path, "VO trajectory"):
        return None, None, None, None
    if not validate_file_path(vio_path, "VIO trajectory"):
        return None, None, None, None
    
    # Compute ATE for VO
    print(f"\nComputing ATE for VO trajectory: {vo_path}")
    ate_vo = run_evo_ape(gt_path, vo_path)
    
    # Compute ATE for VIO
    print(f"\nComputing ATE for VIO trajectory: {vio_path}")
    ate_vio = run_evo_ape(gt_path, vio_path)
    
    # Compute RPE for VO
    print(f"\nComputing RPE for VO trajectory: {vo_path}")
    rpe_vo = run_evo_rpe(gt_path, vo_path)
    
    # Compute RPE for VIO
    print(f"\nComputing RPE for VIO trajectory: {vio_path}")
    rpe_vio = run_evo_rpe(gt_path, vio_path)
    
    return ate_vo, ate_vio, rpe_vo, rpe_vio


def print_results(ate_vo: Optional[float], ate_vio: Optional[float], 
                 rpe_vo: Optional[float], rpe_vio: Optional[float]) -> None:
    """
    Print evaluation results in a formatted table.
    
    Args:
        ate_vo: ATE for VO trajectory
        ate_vio: ATE for VIO trajectory
        rpe_vo: RPE for VO trajectory
        rpe_vio: RPE for VIO trajectory
    """
    print("\n" + "=" * 60)
    print("EVALUATION RESULTS")
    print("=" * 60)
    
    # Check if all metrics were computed successfully
    if any(metric is None for metric in [ate_vo, ate_vio, rpe_vo, rpe_vio]):
        print("Error: Some metrics could not be computed. Check the errors above.")
        return
    
    # Print results table
    print("\n| Method | ATE (m) | RPE (m) | Success (90% ATE reduction) |")
    print("|--------|---------|---------|-----------------------------|")
    print(f"| VO     | {ate_vo:.4f} | {rpe_vo:.4f} | - |")
    
    success = check_success(ate_vo, ate_vio)
    print(f"| VIO    | {ate_vio:.4f} | {rpe_vio:.4f} | {'Yes' if success else 'No'} |")
    
    # Print detailed analysis
    print(f"\nDetailed Analysis:")
    print(f"  VO ATE:  {ate_vo:.6f} meters")
    print(f"  VIO ATE: {ate_vio:.6f} meters")
    
    if ate_vo > 0:
        reduction_percent = (1 - ate_vio / ate_vo) * 100
        print(f"  ATE Reduction: {reduction_percent:.2f}%")
        
        if success:
            print(f"  ✅ SUCCESS: VIO achieved {reduction_percent:.2f}% ATE reduction")
            print(f"     (Required: ≥90%, Achieved: {reduction_percent:.2f}%)")
        else:
            print(f"  ❌ FAILURE: VIO achieved {reduction_percent:.2f}% ATE reduction")
            print(f"     (Required: ≥90%, Achieved: {reduction_percent:.2f}%)")
    
    print(f"\n  VO RPE:  {rpe_vo:.6f} meters")
    print(f"  VIO RPE: {rpe_vio:.6f} meters")
    
    if rpe_vo > 0:
        rpe_reduction = (1 - rpe_vio / rpe_vo) * 100
        print(f"  RPE Reduction: {rpe_reduction:.2f}%")


def main():
    """Main function to run trajectory evaluation."""
    parser = argparse.ArgumentParser(
        description="Evaluate VO and VIO trajectories against ground truth",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python evaluate_trajectories.py --gt groundtruths/7-scenes/chess.txt \\
                                 --vo logs/vo_trajectory.txt \\
                                 --vio logs/vio_trajectory.txt
  
  python evaluate_trajectories.py --gt groundtruths/euroc/MH_01_easy.txt \\
                                 --vo logs/vo.txt \\
                                 --vio logs/vio.txt
        """
    )
    
    parser.add_argument(
        "--gt", "--groundtruth",
        required=True,
        help="Path to ground truth trajectory file (TUM format)"
    )
    
    parser.add_argument(
        "--vo",
        required=True,
        help="Path to VO trajectory file (TUM format)"
    )
    
    parser.add_argument(
        "--vio",
        required=True,
        help="Path to VIO trajectory file (TUM format)"
    )
    
    args = parser.parse_args()
    
    # Compute metrics
    ate_vo, ate_vio, rpe_vo, rpe_vio = compute_metrics(args.gt, args.vo, args.vio)
    
    # Print results
    print_results(ate_vo, ate_vio, rpe_vo, rpe_vio)
    
    # Exit with appropriate code
    if any(metric is None for metric in [ate_vo, ate_vio, rpe_vo, rpe_vio]):
        sys.exit(1)
    
    # Check success criteria
    if ate_vo is not None and ate_vio is not None:
        success = check_success(ate_vo, ate_vio)
        sys.exit(0 if success else 1)
    
    sys.exit(0)


if __name__ == "__main__":
    main() 