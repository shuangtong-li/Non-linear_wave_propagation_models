import matplotlib.pyplot as plt
import numpy as np
import h5py

from PINN_1d import *
from params import LinearHomo1D, LinearHomo1D_2, NonlinearHomo1D

# params = LinearHomo1D()
params = LinearHomo1D_2()
# params = NonlinearHomo1D()

with h5py.File(
    f"data/1d_kWave_BonA_{round(params.BonA)}_Nt_{params.Nt}_Nx_{params.Nx}_local_{params.num_cycles}.mat", "r") as f:
    p_fd = np.array(f["sensor_data"]["p"]).T
    u_fd = np.array(f["sensor_data"]["ux"]).T
    rho_fd = np.array(f["sensor_data"]["rhox"]).T

assert p_fd.shape == (params.Nx, params.Nt), f"Unexpected p_fd shape: {p_fd.shape}"
assert u_fd.shape == (params.Nx, params.Nt), f"Unexpected u_fd shape: {u_fd.shape}"
assert rho_fd.shape == (params.Nx, params.Nt), f"Unexpected rho_fd shape: {rho_fd.shape}"


# --- Modified Plot Part ---
spatial_point = params.detector_pos

plt.figure(figsize=(10, 6), dpi=300)

# Extract the 1D time-series slice for the specified spatial point
pressure_at_x = p_fd[spatial_point, :]

plt.plot(pressure_at_x, color='black', linewidth=1.5)

plt.xlabel(f"Time [s]", fontsize=15)
plt.ylabel("Pressure [mPa]", fontsize=15)
# plt.title(f"Pressure Waveform Over Time at Spatial Point x = {spatial_point}")
plt.grid(True, linestyle='--', alpha=0.5)

plt.tight_layout()
# plt.show()
plt.savefig(f'LW_{params.num_cycles}_alpha0_{params.alpha_0}_x_{spatial_point}_set2.png', dpi=300)
# plt.savefig('period_wave.png', dpi=300)