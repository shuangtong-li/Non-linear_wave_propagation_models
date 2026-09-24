import matplotlib.pyplot as plt
import numpy as np
import h5py

from PINN_1d import *
from params import *

# params = LinearHomo1D()
# params = LinearHomo1D_2()
# params = NonlinearHomo1D()
params = NonlinearHomo1D_2()

with h5py.File(
    f"data/1d_kWave_BonA_{round(params.BonA)}_Nt_{params.Nt}_Nx_{params.Nx}_local_{params.num_cycles}.mat", "r") as f:
    p_fd = np.array(f["sensor_data"]["p"]).T
    u_fd = np.array(f["sensor_data"]["ux"]).T
    rho_fd = np.array(f["sensor_data"]["rhox"]).T

assert p_fd.shape == (params.Nx, params.Nt), f"Unexpected p_fd shape: {p_fd.shape}"
assert u_fd.shape == (params.Nx, params.Nt), f"Unexpected u_fd shape: {u_fd.shape}"
assert rho_fd.shape == (params.Nx, params.Nt), f"Unexpected rho_fd shape: {rho_fd.shape}"


data = p_fd

plt.figure(figsize=(10, 6))

plt.imshow(
    data, 
    cmap='coolwarm', 
    aspect='auto', 
    origin='lower'
)

plt.xlabel(f"Time steps (Nt = {params.Nt})")
plt.ylabel(f"Spatial Grid (Nx = {params.Nx})")
plt.title("2D Color Map of Pressure Field (p_fd)")

cbar = plt.colorbar(pad=0.02, aspect=15)
cbar.set_label("Pressure (p)")

plt.tight_layout()

plt.savefig("LW_3_alpha0_1e-6_heatmap.png")
# plt.show()