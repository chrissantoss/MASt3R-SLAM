# MASt3R-SLAM IMU Integration Data

## Files
- `imu_preintegrated.csv`: CSV format with timestamps, deltas, and confidence
- `imu_preintegrated.npy`: NumPy array format for direct loading

## Usage in MASt3R-SLAM config
```yaml
use_imu: true
imu_data_path: path/to/imu_preintegrated.npy
```

Generated: 2025-07-24 11:47:57
