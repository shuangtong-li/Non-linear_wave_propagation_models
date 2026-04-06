import numpy as np
import matplotlib.pyplot as plt
import h5py


def plot_2d_all_models(p_mendousse, t_fd, p_pred_t, p_fd_line, i, x_trial, lambda_PDE=None, save=False, save_path=None):  
    # p_fd_line = p_fd_line.detach().cpu().numpy().flatten() if torch.is_tensor(p_fd_line) else np.array(p_fd_line).flatten()
    # p_pred_t = p_pred_t.detach().cpu().numpy().flatten() if torch.is_tensor(p_pred_t) else np.array(p_pred_t).flatten()

    plt.figure(figsize=(9,4))
    
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), sharex=True, sharey=True)

    # plotting K-Wave, PINN and mendousse solutions
    axes[0].plot(t_fd, p_fd_line, label="K-Wave solution", color="red", linewidth=0.8)
    axes[0].plot(t_fd, p_pred_t, label="PINN prediction", color="blue", linewidth=0.8)
    axes[0].plot(t_fd, p_mendousse, label="Mendousse solution", color="black", linestyle="--", linewidth=0.8)
    axes[0].set_xlabel("t [s]")
    axes[0].set_ylabel("Pressure [mPa]")
    axes[0].legend()
    axes[0].set_title(f"K-Wave vs PINN at Step {i}")

    # plotting difference of KWave solution, PINN solution between the mendousse solution
    axes[1].axhline(0.0, color='black', linestyle='--', linewidth=0.8)
    axes[1].plot(t_fd, p_mendousse - p_fd_line, label="K-Wave solution", color="red", linewidth=0.8)
    axes[1].plot(t_fd, p_mendousse - p_pred_t, label="PINN prediction", color="blue", linewidth=0.8)
    axes[1].set_xlabel("t [s]")
    axes[1].set_ylabel("Pressure $p$ [mPa]")
    axes[1].legend()
    axes[1].set_title(f"Difference from mendousse at Step {i}")

    plt.tight_layout()
    
    if save_path is not None:
        save_path = save_path.replace(".png", "_p.png")
        plt.savefig(save_path, dpi=300)
    elif save and lambda_PDE is not None: 
        plt.savefig(f"figures/1d_linear_homo/2d_fixed_p_x_point_{x_trial}_step_{i}_lambda_{lambda_PDE}.png", dpi=300)
    elif save: 
        plt.savefig(f"figures/1d_linear_homo/supervised_learning/2d_fixed_p_x_point_{x_trial}_step_{i}.png", dpi=300)
    else: 
        plt.show()
    
    plt.close(fig)

def plot_2d_u_rho(t_fd, u_pred_t, u_fd_line, rho_pred_t, rho_fd_line, i, x_trial, lambda_PDE=None, save=False, save_path=None):  
    # p_fd_line = p_fd_line.detach().cpu().numpy().flatten() if torch.is_tensor(p_fd_line) else np.array(p_fd_line).flatten()
    # p_pred_t = p_pred_t.detach().cpu().numpy().flatten() if torch.is_tensor(p_pred_t) else np.array(p_pred_t).flatten()

    plt.figure(figsize=(9,4))
    
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), sharex=True)

    # plotting K-Wave, PINN and mendousse solutions
    axes[0].plot(t_fd, u_fd_line, label="K-Wave solution", color="red", linewidth=0.8)
    axes[0].plot(t_fd, u_pred_t, label="PINN prediction", color="blue", linewidth=0.8)
    axes[0].set_xlabel("t [s]")
    axes[0].set_ylabel(r"Velocity $u$ [$\mathrm{m\,s^{-1}}$]")
    axes[0].legend()
    axes[0].set_title(f"K-Wave vs PINN at Step {i}")

    # plotting difference of KWave solution, PINN solution between the mendousse solution
    axes[1].axhline(0.0, color='black', linestyle='--', linewidth=0.8)
    axes[1].plot(t_fd, rho_fd_line, label="K-Wave solution", color="red", linewidth=0.8)
    axes[1].plot(t_fd, rho_pred_t, label="PINN prediction", color="blue", linewidth=0.8)
    axes[1].set_xlabel("t [s]")
    axes[1].set_ylabel(r"Density $\rho$ [$\mathrm{kg\,m^{-3}}$]")
    axes[1].legend()
    axes[1].set_title(f"Difference from mendousse at Step {i}")

    plt.tight_layout()
    
    if save_path is not None:
        save_path = save_path.replace(".png", "_u_rho.png")
        plt.savefig(save_path, dpi=300)
    elif save and lambda_PDE is not None: 
        plt.savefig(f"figures/1d_linear_homo/2d_fixed_u_rho_x_point_{x_trial}_step_{i}_lambda_{lambda_PDE}.png", dpi=300)
    elif save: 
        plt.savefig(f"figures/1d_linear_homo/supervised_learning/2d_fixed_u_rho_x_point_{x_trial}_step_{i}.png", dpi=300)
    else: 
        plt.show()

    plt.close(fig)

def plot_2d_fixed_t(x_fd, p_pred_x, p_fd_line, i, t_trial, save=False):
    plt.figure(figsize=(9,4))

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
    
    plt.close()

def plot_mendousse(xt_mendousse, p_pred_mendousse, p_mendousse_line, i):
    plt.figure(figsize=(9,4))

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

    plt.close()

def plot_2d_pinn(p_mendousse, t_fd, p_pred_t, i, check_x_point, save=False, save_path=None):  

    fig, axes = plt.subplots(2, 1, figsize=(8,6), sharex=True, sharey=True)

    # plotting K-Wave, PINN and mendousse solutions
    axes[0].plot(t_fd, p_pred_t, label="PINN prediction", color="blue", linewidth=0.8)
    axes[0].plot(t_fd, p_mendousse, label="Mendousse solution", color="black", linestyle="--", linewidth=0.8)
    axes[0].set_xlabel("t [s]")
    axes[0].set_ylabel("Pressure [mPa]")
    axes[0].legend()
    axes[0].set_title(f"K-Wave vs PINN at Step {i}, point {check_x_point}")

    # plotting difference of KWave solution, PINN solution between the mendousse solution
    axes[1].axhline(0.0, color='black', linestyle='--', linewidth=0.8)
    axes[1].plot(t_fd, p_mendousse - p_pred_t, label="PINN prediction", color="blue", linewidth=0.8)
    axes[1].set_xlabel("t [s]")
    axes[1].set_ylabel("Pressure $p$ [mPa]")
    axes[1].legend()
    axes[1].set_title(f"Difference from mendousse at Step {i}, point {check_x_point}")

    plt.tight_layout()
    
    if save_path is not None:
        save_path = save_path.replace(".png", "_p.png")
        plt.savefig(save_path, dpi=300)
    elif save: 
        plt.savefig(f"figures/1d_linear_homo/pinn_prediction/2d_fixed_p_x_point_{check_x_point}_step_{i}.png", dpi=300)
    else: 
        plt.show()
    
    plt.close(fig)

def plot_2d_pinn_src(p_mendousse, t_fd, p_pred_t, S_M, i, check_x_point, save=False, save_path=None):  

    fig, axes = plt.subplots(2, 1, figsize=(8,6), sharex=True, sharey=True)

    # plotting K-Wave, PINN and mendousse solutions
    axes[0].plot(t_fd, p_pred_t, label="PINN prediction", color="blue", linewidth=0.8)
    axes[0].plot(t_fd, S_M, label="source", color="red", linewidth=0.8)
    axes[0].plot(t_fd, p_mendousse, label="Mendousse solution", color="black", linestyle="--", linewidth=0.8)
    axes[0].set_xlabel("t [s]")
    axes[0].set_ylabel("Pressure [mPa]")
    axes[0].legend()
    axes[0].set_title(f"PINN at Step {i}, source point")

    # plotting difference of KWave solution, PINN solution between the mendousse solution
    axes[1].axhline(0.0, color='black', linestyle='--', linewidth=0.8)
    axes[1].plot(t_fd, p_mendousse - p_pred_t, label="PINN prediction", color="blue", linewidth=0.8)
    axes[1].set_xlabel("t [s]")
    axes[1].set_ylabel("Pressure $p$ [mPa]")
    axes[1].legend()
    axes[1].set_title(f"Difference from mendousse at Step {i}, point {check_x_point}")

    plt.tight_layout()
    
    if save_path is not None:
        save_path = save_path.replace(".png", "_p.png")
        plt.savefig(save_path, dpi=300)
    elif save: 
        plt.savefig(f"figures/1d_linear_homo/pinn_prediction/2d_fixed_p_x_point_{check_x_point}_step_{i}.png", dpi=300)
    else: 
        plt.show()
    
    plt.close(fig)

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
    
    plt.close()

def load_mat_file(BonA, Nt, Nx):
    with h5py.File(
        f"data/1d_kWave_BonA_{round(BonA)}_Nt_{Nt}_Nx_{Nx}.mat", "r"
    ) as f:
        p_fd = np.array(f["sensor_data"]["p"]).T
        u_fd = np.array(f["sensor_data"]["ux"]).T
        rho_fd = np.array(f["sensor_data"]["rho"]).T
    return p_fd, u_fd, rho_fd

def plot_amplitude(f_index, f_value, mendousse_f_index, mendousse_f_value, kwave_f_index, kwave_f_value, step, save=False):
    fig = plt.figure(figsize=(9, 4))

    plt.subplot(1, 2, 1)
    plt.plot(mendousse_f_index, mendousse_f_value, color="black", label="Mendousse")
    plt.plot(f_index, f_value, color="blue", label="PINN")
    plt.xlabel("Frequency [Hz]")
    plt.ylabel("Amplitude [MPa]")
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(mendousse_f_index, mendousse_f_value, color="black", label="Mendousse")
    plt.plot(kwave_f_index, kwave_f_value, color="red", label="K-Wave")
    plt.xlabel("Frequency [Hz]")
    plt.ylabel("Amplitude [MPa]")
    plt.legend()

    if save:
        plt.savefig(f"figures/1d_linear_homo/amplitude_step_{step}.png", dpi=300)
    else:
        plt.show()