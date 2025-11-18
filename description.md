# 🧠 Project: Visual-Inertial Integration for MASt3R-SLAM

## 🎯 Objective

Augment the open-source [MASt3R-SLAM](https://github.com/rmurai0610/MASt3R-SLAM) monocular SLAM system with IMU data to reduce **live pose drift**.  
Past trajectory correction is secondary — only if it aids in real-time pose improvement.  
Baseline evaluation will be run using VO-only to quantify drift.

---

## 📆 Timeline & Budget

- **Start Date**: July 22, 2025  
- **End Date**: August 7, 2025  
- **Budget**: Up to **$3,000** (based on ≥90% ATE reduction and reproducibility)

---

## 📦 Deliverables

- ✅ Codebase: MASt3R-SLAM + IMU integration
- ✅ Trajectory plots: VO vs VIO vs GPS
- ✅ Metrics: ATE and RPE against ground truth
- ✅ Success Criteria: ≥90% ATE reduction (VO → VIO)

---

## 📥 Input Data

- Video sequence (monocular)
- Timestamped IMU data:
  - Accelerometer (linear acceleration)
  - Gyroscope (angular velocity)
- Ground truth trajectory (GPS)
- Optional: Use additional datasets (e.g., EuRoC, TUM-VI) for testing
- Notes:
  - Time sync between camera and IMU is assumed accurate
  - IMU is rigidly mounted; extrinsic calibration is **unknown**
  - Camera intrinsics may be missing but are available if needed

---

## ⚙️ Technical Requirements

- **Development:** Python + NumPy/CUDA is acceptable
- **Deployment Platform:** Jetson Orin NX
- **Real-time:** Required for final implementation, but **not necessary during initial dev**
- **Libraries:** Free to use pybind11, GTSAM, Eigen, etc. (optional)

---

## 🔄 SLAM Integration Requirements

- Modify MASt3R-SLAM to **accept pose priors**
- Attempt to **feed EKF-updated pose back into the SLAM pipeline**
- Pose prior must be injected **before each frame is processed**

---

## 🛠 Implementation Breakdown

### 1. IMU Preprocessing
- Parse accelerometer + gyroscope logs
- Synchronize data to image frames
- (Optional) Perform IMU preintegration between frames

### 2. Sensor Fusion
- **Prediction** step: Integrate IMU to estimate motion (dead reckoning)
- **Update** step: Correct with visual pose from MASt3R-SLAM
- Recommended: Extended Kalman Filter (EKF) or Error-State EKF
- Optional: Use factor graph optimizer (e.g., GTSAM)

### 3. SLAM System Modification
- Inject pose priors into the MASt3R-SLAM tracking module
- Modify the backend factor graph if necessary
- If possible, close the loop by feeding back filtered pose estimates

### 4. Evaluation
- Align estimated and ground truth trajectories (SE(3))
- Compute and compare:
  - Absolute Trajectory Error (ATE)
  - Relative Pose Error (RPE)
- Generate overlay plots:
  - VO trajectory
  - VIO trajectory
  - GPS trajectory

### 5. Deployment Preparation
- Ensure code can run on Jetson Orin NX (ARM64 + CUDA)
- Create build scripts or container environment for deployment
- Measure runtime latency and FPS (final phase only)

---

## 🗂 Suggested Folder Structure

├─ imu_fusion/
│ ├─ imu_parser.py
│ ├─ preintegration.py
│ └─ ekf.py
├─ mast3r_slam_mod/
│ └─ slam_with_priors.py
├─ evaluation/
│ ├─ align_trajectories.py
│ ├─ compute_metrics.py
│ └─ plot_results.py
├─ run_configs/
│ ├─ vo_baseline.yaml
│ └─ vio_config.yaml
└─ jetson_deploy/
├─ Dockerfile.jetson
└─ build_and_run.sh

---

## ✅ Recap: Full Spec Coverage

| Section                 | Covered |
|------------------------|---------|
| Scope & Purpose        | ✅      |
| Inputs & Data          | ✅      |
| SLAM Model Internals   | ✅      |
| Technical Choices      | ✅      |
| Testing & Evaluation   | ✅      |
| Deployment & Runtime   | ✅      |
| Timeline & Budget      | ✅      |
| Implementation Details | ✅      |

---
