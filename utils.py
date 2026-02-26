import numpy as np
import matplotlib.pyplot as plt
import torch
import h5py
import pandas as pd

from params import LinearHomo1D

def load_mendousse_data(params: LinearHomo1D):
    try:
        mendousse_data = pd.read_excel(f"data/1d_mendousse_BonA_{round(params.BonA)}_Nt_{params.Nt}_Nx_{params.Nx}.xlsx")
        p_mendousse = mendousse_data.values.flatten().reshape(-1, 1)
        return p_mendousse
    except:
        print("Warning: Could not load mendousse solution.")

def plot_2d_fixed_x(t_fd, p_pred_t, p_fd_line, i, x_trial, lambda_PDE=None, save=False):
    p_mendousse = load_mendousse_data(LinearHomo1D())

    p_fd_line = p_fd_line.detach().cpu().numpy().flatten() if torch.is_tensor(p_fd_line) else np.array(p_fd_line).flatten()
    p_pred_t = p_pred_t.detach().cpu().numpy().flatten() if torch.is_tensor(p_pred_t) else np.array(p_pred_t).flatten()
    p_mendousse = np.array(p_mendousse).flatten()

    plt.figure(figsize=(8,4))
    
    # plotting PINN solution prediction at x = detector position (params.x)
    plt.subplot(1, 2, 1)
    plt.plot(t_fd, p_fd_line, label="K-Wave solution", color="grey", linewidth=0.8)
    plt.plot(t_fd, p_pred_t, label="PINN prediction", color="green", linewidth=0.8)
    plt.plot(t_fd, p_mendousse, label="Mendousse solution", color="blue", linewidth=0.8)    
    plt.xlabel("t [s]")
    plt.ylabel("Pressure [mPa]")
    plt.legend()
    plt.title(f"K-Wave vs PINN at Step {i}, x={x_trial:.4f} m")

    # plotting mendousse solution, KWave solution vs PINN solution at detector position
    plt.subplot(1, 2, 2)
    plt.plot(t_fd, p_mendousse-p_fd_line, label="K-Wave solution", color="grey", linewidth=0.8)
    plt.plot(t_fd, p_mendousse-p_pred_t, label="PINN prediction", color="green", linewidth=0.8)
    plt.xlabel("t [s]")
    plt.ylabel("Pressure [mPa]")
    plt.legend()
    plt.title(f"Difference from mendousse at Step {i}, x={x_trial:.4f} m")

    plt.tight_layout()
    
    if save and lambda_PDE is not None: 
        plt.savefig(f"figures/1d_linear_homo/2d_fixed_x_{x_trial:.2e}_step_{i}_lambda_{lambda_PDE}.png", dpi=300)
    elif save: 
        plt.savefig(f"figures/1d_linear_homo/2d_fixed_x_{x_trial:.2e}_step_{i}.png", dpi=300)
    else: 
        plt.show()

def plot_2d_fixed_t(x_fd, p_pred_x, p_fd_line, i, t_trial, save=False):
    plt.figure(figsize=(8,4))

    # plotting K-Wave solution vs PINN solution at t = t_trial
    plt.subplot(1, 2, 1)
    plt.plot(x_fd, p_pred_x, label="PINN prediction", color="green", linewidth=0.8)
    plt.xlabel("x [mm]")
    plt.ylabel("Pressure [mPa]")
    plt.legend()
    plt.title(f"PINN prediction at Step {i}, t={t_trial:.2e} s")

    # plotting analytical solution vs PINN solution at t = t_trial
    plt.subplot(1, 2, 2)
    plt.plot(x_fd, p_fd_line, label="K-Wave solution", color="grey", linewidth=0.8)
    plt.plot(x_fd, p_pred_x, label="PINN prediction", color="green", linewidth=0.8)
    plt.xlabel("x [mm]")
    plt.ylabel("Pressure [mPa]")
    plt.legend()
    plt.title(f"K-Wave vs PINN at Step {i}, t={t_trial:.2e} s")

    plt.tight_layout()

    if save: 
        plt.savefig(f"figures/1d_linear_homo/2d_fixed_t_{t_trial:.2e}_step_{i}.png", dpi=300)
    else: 
        plt.show()

def plot_2d_mendousse(xt_mendousse, p_pred_mendousse, p_mendousse_line, i):
    plt.figure(figsize=(8,4))

    # plotting K-Wave solution vs PINN solution at t = t_trial
    plt.subplot(1, 2, 1)
    plt.plot(xt_mendousse, p_pred_mendousse, label="PINN prediction", color="green", linewidth=0.8)
    plt.xlabel("Distance [mm]")
    plt.ylabel("Pressure [mPa]")
    plt.legend()
    plt.title(f"PINN prediction at Step {i}")

    # plotting analytical solution vs PINN solution at t = t_trial
    plt.subplot(1, 2, 2)
    plt.plot(xt_mendousse, p_mendousse_line, label="Mendousse solution", color="grey", linewidth=0.8)
    plt.plot(xt_mendousse, p_pred_mendousse, label="PINN prediction", color="green", linewidth=0.8)
    plt.xlabel("Distance [mm]")
    plt.ylabel("Pressure [mPa]")
    plt.legend()
    plt.title(f"Mendousse vs PINN at Step {i}")

    plt.tight_layout()
    plt.show()

def plot_3d(X3, T3, P_true_3d, P_pred_3d, i, label='p', save=False):
    fig = plt.figure(figsize=(14, 5))

    ax1 = fig.add_subplot(122, projection="3d")
    ax1.plot_surface(X3, T3, P_pred_3d, cmap="viridis")
    ax1.set_title(f"PINN Prediction (step {i})")
    ax1.set_xlabel("x [m]")
    ax1.set_ylabel("t [s]")
    ax1.set_zlabel(label)
    
    ax2 = fig.add_subplot(121, projection="3d")
    ax2.plot_surface(X3, T3, P_true_3d, cmap="viridis")
    ax2.set_title("k-Wave Solution")
    ax2.set_xlabel("x [m]")
    ax2.set_ylabel("t [s]")
    ax2.set_zlabel(label)

    plt.tight_layout()

    if save: 
        plt.savefig(f"figures/1d_linear_homo/3d_step_{i}_{label}.png", dpi=300)
    else: 
        plt.show()

def load_mat_file(BonA, Nt, Nx):
    with h5py.File(
        f"data/1d_kWave_BonA_{round(BonA)}_Nt_{Nt}_Nx_{Nx}.mat", "r"
    ) as f:
        p_fd = np.array(f["sensor_data"]["p"]).T
        u_fd = np.array(f["sensor_data"]["ux"]).T
        rho_fd = np.array(f["sensor_data"]["rho"]).T
    return p_fd, u_fd, rho_fd
