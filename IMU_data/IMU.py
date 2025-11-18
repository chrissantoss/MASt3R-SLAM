# Import necessary libraries
import torch  # PyTorch for tensor operations and automatic differentiation
import pypose as pp  # PyPose library for pose representation and IMU integration
import pandas  # For reading and processing CSV data
from matplotlib import pyplot as plt  # For visualization (not used in active code)
import roma  # Library for rotation mathematics (imported but not directly used)


def get_sensor_data(imu_data_fn, device):
    """
    Load IMU sensor data from a CSV file and convert to PyTorch tensors.
    
    Args:
        imu_data_fn: Filename of the CSV containing IMU data
        device: PyTorch device (CPU/GPU) to place tensors on
    """
    # Read the CSV file into a pandas DataFrame
    df = pandas.read_csv(imu_data_fn)

    # Extract timestamps as numpy array (not converted to tensor)
    timestamps = df['timestamp'].values
    
    # Convert each accelerometer axis to a separate tensor
    # Each tensor has shape [num_samples] and contains float32 values
    acc0 = torch.tensor(df['accelerometer_m_s2[0]'].values, device=device, dtype=torch.float32)
    acc1 = torch.tensor(df['accelerometer_m_s2[1]'].values, device=device, dtype=torch.float32)
    acc2 = torch.tensor(df['accelerometer_m_s2[2]'].values, device=device, dtype=torch.float32)
    
    # Stack the three 1D tensors into a single 2D tensor with shape [num_samples, 3]
    # dim=-1 means stack along the last dimension
    acc = torch.stack((acc0, acc1, acc2), dim=-1)
    
    # Disable gradient tracking for accelerometer data
    # This prevents these measurements from being modified during optimization
    acc.requires_grad = False

    # Similar process for gyroscope data - convert each axis to tensor
    gyro0 = torch.tensor(df['gyro_rad[0]'].values, device=device, dtype=torch.float32)
    gyro1 = torch.tensor(df['gyro_rad[1]'].values, device=device, dtype=torch.float32)
    gyro2 = torch.tensor(df['gyro_rad[2]'].values, device=device, dtype=torch.float32)
    
    # Stack into a single tensor with shape [num_samples, 3]
    gyro = torch.stack((gyro0, gyro1, gyro2), dim=-1)
    
    # Disable gradient tracking for gyroscope data
    gyro.requires_grad = False

    # Extract time-related data from the CSV
    # acc_integral_dt represents the time intervals between accelerometer measurements
    acc_integral_dt = torch.tensor(df['accelerometer_integral_dt'].values, device=device, dtype=torch.float32)
    
    # Relative timestamps for accelerometer readings
    accelerometer_timestamp_relative = torch.tensor(df['accelerometer_timestamp_relative'].values, device=device, dtype=torch.float32)
    
    # Time intervals between gyroscope measurements
    gyro_integral_dt = torch.tensor(df['gyro_integral_dt'].values, device=device, dtype=torch.float32)
    
    # Disable gradient tracking for all time-related tensors
    gyro_integral_dt.requires_grad = False
    accelerometer_timestamp_relative.requires_grad = False
    acc_integral_dt.requires_grad = False

    # Return all data as a dictionary for easy access
    return {
        'timestamps': timestamps,
        'acc': acc,  # Shape: [num_samples, 3]
        'gyro': gyro,  # Shape: [num_samples, 3]
        'acc_integral_dt': acc_integral_dt,  # Shape: [num_samples]
        'accelerometer_timestamp_relative': accelerometer_timestamp_relative,  # Shape: [num_samples]
        'gyro_integral_dt': gyro_integral_dt  # Shape: [num_samples]
    }


def get_gps_data(gps_data_fn, device):
    """
    Load GPS data from a CSV file and convert to PyTorch tensors.
    
    Args:
        gps_data_fn: Filename of the CSV containing GPS data
        device: PyTorch device (CPU/GPU) to place tensors on
    """
    # Read the CSV file into a pandas DataFrame
    df = pandas.read_csv(gps_data_fn)

    # Extract timestamps as numpy array
    timestamps = df['timestamp'].values
    
    # Convert GPS coordinates to tensors
    lat = torch.tensor(df['latitude_deg'].values, device=device, dtype=torch.float32)
    lon = torch.tensor(df['longitude_deg'].values, device=device, dtype=torch.float32)
    alt = torch.tensor(df['altitude_m'].values, device=device, dtype=torch.float32)

    # Return GPS data as a dictionary
    return {
        'timestamps': timestamps,
        'lat': lat,  # Shape: [num_samples]
        'lon': lon,  # Shape: [num_samples]
        'alt': alt  # Shape: [num_samples]
    }


# Define input filenames for IMU and GPS data
imu_data_fn = 'GX010021_sensor_combined_0.csv'  # Use relative path in current directory
gps_data_fn = 'GX010021_vehicle_gps_position_0.csv'

# Load IMU data using the function defined above, placing tensors on CPU
data = get_sensor_data(imu_data_fn, device=torch.device('cpu'))

# Extract time intervals and add a dimension to make shape [num_samples, 1]
# This reshaping is needed for broadcasting in later operations
dt = data['acc_integral_dt'][:, None]  # Shape changes from [num_samples] to [num_samples, 1]

# Extract accelerometer and gyroscope data
acc = data['acc']  # Shape: [num_samples, 3]
gyro = data['gyro']  # Shape: [num_samples, 3]

# Commented out code for initializing gravity direction using initial accelerometer readings
# init_acc = acc[:200]  # Take first 200 samples
# unit_z = torch.zeros_like(init_acc)  # Create tensor of zeros with same shape
# unit_z[:,2] = 1.0  # Set z-component to 1 (unit vector in z direction)

# Initialize parameters to be optimized:
# 1. Gravity direction as a quaternion [x,y,z,w] with gradients enabled
grav_dir = torch.tensor([0.0, 0.0, 0.0, 1.0], device='cpu', requires_grad=True)

# 2. Accelerometer bias vector with gradients enabled
acc_bias = torch.tensor([0.0, 0.0, 0.0], device='cpu', requires_grad=True)

# 3. Gyroscope bias vector with gradients enabled
gyro_bias = torch.tensor([0.0, 0.0, 0.0], device='cpu', requires_grad=True)


# Initialize starting conditions for IMU integration:
# 1. Initial rotation as identity (no rotation)
r0 = pp.identity_SO3(requires_grad=False)

# 2. Initial position as zero vector
p0 = torch.zeros(3, requires_grad=False)

# 3. Initial velocity as zero vector
v0 = torch.zeros(3, requires_grad=False)


# Create IMU preintegrator with initial position, rotation, and velocity
imu_integrator = pp.module.IMUPreintegrator(p0, r0, v0)

# Commented out test code for visualizing integration results
# rot = pp.SO3(torch.tensor([ 0.7824,  0.6132, -0.0877,  0.0646]))
# out = imu_integrator(dt, gyro=gyro, acc=acc, rot=rot)
# plt.plot(out['pos'][0])
# plt.show()
# exit()


# Reshape data for batch processing:
# Add batch dimension at front and extra dimension at end for dt
dt = data['acc_integral_dt'][None, :, None]  # Shape: [1, num_samples, 1]

# Add batch dimension at front for acc and gyro
acc = data['acc'][None, :, :]  # Shape: [1, num_samples, 3]
gyro = data['gyro'][None, :, :]  # Shape: [1, num_samples, 3]

# Commented out SGD optimizer option
# optimizer = torch.optim.SGD([grav_dir, acc_bias, gyro_bias], lr = 1e-9, momentum=0.9, nesterov=True)

# Create Adam optimizer to update the three parameter tensors
optimizer = torch.optim.Adam([grav_dir, acc_bias, gyro_bias], lr=1e-4)

# Enable gradient tracking for the optimization process
torch.set_grad_enabled(True)

# Optimization loop - runs for 100,000 iterations
for i in range(100000):
    # Reset gradients from previous iteration
    optimizer.zero_grad()
    
    # Convert quaternion gravity direction to SO3 rotation representation
    grav_dir_SO3 = pp.SO3(grav_dir)
    
    # Apply bias correction to gyroscope data (first 200 samples only)
    # Add dimensions to gyro_bias for broadcasting: [3] -> [1, 1, 3]
    gyro_corr = gyro[:,:200] - gyro_bias[None, None, :]  # Shape: [1, 200, 3]
    
    # Apply bias correction to accelerometer data (first 200 samples only)
    # Add dimensions to acc_bias for broadcasting: [3] -> [1, 1, 3]
    acc_corr = acc[:,:200] - acc_bias[None, None, :]  # Shape: [1, 200, 3]
    
    # Integrate IMU data using corrected values and gravity direction
    out = imu_integrator.integrate(dt[:,:200], gyro=gyro_corr, acc=acc_corr, rot=grav_dir_SO3)
    
    # Extract velocity delta from integration results
    dv_pred = out['Dv']  # Shape depends on integration output
    
    # Commented out alternative loss function
    # loss = torch.mean(torch.abs(dv_pred))
    
    # Compute loss as mean squared error + mean absolute error of velocity delta
    # This loss will be minimized when velocity remains consistent (expected with correct biases)
    loss = torch.mean(dv_pred**2) + torch.mean(torch.abs(dv_pred))
    
    # Compute gradients of loss with respect to parameters
    # retain_graph=True allows reusing the computation graph in next iteration
    loss.backward(retain_graph=True)
    
    # Print progress every 1000 iterations
    if i % 1000 == 0:
        print(f"Iteration {i}, Loss: {loss.item()}, Grav Dir: {grav_dir.data}")
        print(f"Acc Bias: {acc_bias.data}, Gyro Bias: {gyro_bias.data}")
    
    # Update parameters using computed gradients
    optimizer.step()
    
    # Normalize gravity direction quaternion to maintain unit length
    # Using with torch.no_grad() to prevent this operation from being tracked in gradient computation
    with torch.no_grad():
        grav_dir.data = grav_dir.data / torch.linalg.norm(grav_dir.data)


