import torch
import pypose as pp
import pandas
from matplotlib import pyplot as plt
import roma


def get_sensor_data(imu_data_fn, device):

    df = pandas.read_csv(imu_data_fn)

    timestamps = df['timestamp'].values
    acc0 = torch.tensor(df['accelerometer_m_s2[0]'].values, device=device, dtype=torch.float32)
    acc1 = torch.tensor(df['accelerometer_m_s2[1]'].values, device=device, dtype=torch.float32)
    acc2 = torch.tensor(df['accelerometer_m_s2[2]'].values, device=device, dtype=torch.float32)
    acc = torch.stack((acc0, acc1, acc2), dim=-1)
    acc.requires_grad = False

    gyro0 = torch.tensor(df['gyro_rad[0]'].values, device=device, dtype=torch.float32)
    gyro1 = torch.tensor(df['gyro_rad[1]'].values, device=device, dtype=torch.float32)
    gyro2 = torch.tensor(df['gyro_rad[2]'].values, device=device, dtype=torch.float32)
    gyro = torch.stack((gyro0, gyro1, gyro2), dim=-1)
    gyro.requires_grad = False

    acc_integral_dt = torch.tensor(df['accelerometer_integral_dt'].values, device=device, dtype=torch.float32)
    accelerometer_timestamp_relative = torch.tensor(df['accelerometer_timestamp_relative'].values, device=device, dtype=torch.float32)
    gyro_integral_dt = torch.tensor(df['gyro_integral_dt'].values, device=device, dtype=torch.float32)
    gyro_integral_dt.requires_grad = False
    accelerometer_timestamp_relative.requires_grad = False
    acc_integral_dt.requires_grad = False

    return {
        'timestamps': timestamps,
        'acc': acc,
        'gyro': gyro,
        'acc_integral_dt': acc_integral_dt,
        'accelerometer_timestamp_relative': accelerometer_timestamp_relative,
        'gyro_integral_dt': gyro_integral_dt
    }

def get_gps_data(gps_data_fn, device):
    df = pandas.read_csv(gps_data_fn)

    timestamps = df['timestamp'].values
    lat = torch.tensor(df['latitude_deg'].values, device=device, dtype=torch.float32)
    lon = torch.tensor(df['longitude_deg'].values, device=device, dtype=torch.float32)
    alt = torch.tensor(df['altitude_m'].values, device=device, dtype=torch.float32)

    return {
        'timestamps': timestamps,
        'lat': lat,
        'lon': lon,
        'alt': alt
    }

imu_data_fn = 'GX010021_sensor_combined_0.csv'  # Use relative path in current directory
gps_data_fn = 'GX010021_vehicle_gps_position_0.csv'

data = get_sensor_data(imu_data_fn, device=torch.device('cpu'))

dt = data['acc_integral_dt'][:, None]
acc = data['acc']
gyro = data['gyro']

# init_acc = acc[:200]
# unit_z = torch.zeros_like(init_acc)
# unit_z[:,2] = 1.0

grav_dir = torch.tensor([0.0, 0.0, 0.0, 1.0], device='cpu', requires_grad=True)
acc_bias = torch.tensor([0.0, 0.0, 0.0], device='cpu', requires_grad=True)
gyro_bias = torch.tensor([0.0, 0.0, 0.0], device='cpu', requires_grad=True)


r0 = pp.identity_SO3(requires_grad=False)
p0 = torch.zeros(3, requires_grad=False)
v0 = torch.zeros(3, requires_grad=False)


imu_integrator = pp.module.IMUPreintegrator(p0, r0, v0)

# rot = pp.SO3(torch.tensor([ 0.7824,  0.6132, -0.0877,  0.0646]))
# out = imu_integrator(dt, gyro=gyro, acc=acc, rot=rot)
# plt.plot(out['pos'][0])
# plt.show()
# exit()


dt = data['acc_integral_dt'][None, :, None]
acc = data['acc'][None, :, :]
gyro = data['gyro'][None, :, :]

# optimizer = torch.optim.SGD([grav_dir, acc_bias, gyro_bias], lr = 1e-9, momentum=0.9, nesterov=True)
optimizer = torch.optim.Adam([grav_dir, acc_bias, gyro_bias], lr=1e-4)

torch.set_grad_enabled(True)
for i in range(100000):
    optimizer.zero_grad()
    grav_dir_SO3 = pp.SO3(grav_dir)
    gyro_corr = gyro[:,:200] - gyro_bias[None, None, :]
    acc_corr = acc[:,:200] - acc_bias[None, None, :]
    out = imu_integrator.integrate(dt[:,:200], gyro=gyro_corr, acc=acc_corr, rot=grav_dir_SO3)
    dv_pred = out['Dv']
    # loss = torch.mean(torch.abs(dv_pred))
    loss = torch.mean(dv_pred**2) + torch.mean(torch.abs(dv_pred))
    loss.backward(retain_graph=True)
    if i % 1000 == 0:
        print(f"Iteration {i}, Loss: {loss.item()}, Grav Dir: {grav_dir.data}")
        print(f"Acc Bias: {acc_bias.data}, Gyro Bias: {gyro_bias.data}")
    optimizer.step()
    with torch.no_grad():
        grav_dir.data = grav_dir.data / torch.linalg.norm(grav_dir.data)


