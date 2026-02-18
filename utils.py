import numpy as np
import matplotlib.pyplot as plt
import h5py
import os
from scipy.io import loadmat
import pandas as pd

from params import LinearHomo1D

def load_mendousse_data(params: LinearHomo1D):
    try:
        mendousse_data = pd.read_excel(f"data/1d_mendousse_Nt_{params.Nt}_Nx_{params.Nx}.xlsx")
        p_mendousse = mendousse_data.values.flatten().reshape(-1, 1)
        return p_mendousse
    except:
        print("Warning: Could not load mendousse solution.")

def plot_2d_fixed_x(t_fd, p_pred_t, p_fd_line, i, x_trial):
    p_mendousse = load_mendousse_data(LinearHomo1D())
    plt.figure(figsize=(8,4))
    
    # plotting PINN solution prediction at x = detector position (params.x)
    plt.subplot(1, 2, 1)
    plt.plot(t_fd, p_pred_t, label="PINN prediction", color="green", linewidth=0.8)
    plt.xlabel("t [s]")
    plt.ylabel("Pressure [mPa]")
    plt.legend()
    plt.title(f"PINN prediction at Step {i}, x={x_trial:.4f} m")

    # plotting mendousse solution, KWave solution vs PINN solution at detector position
    plt.subplot(1, 2, 2)
    plt.plot(t_fd, p_fd_line, label="K-Wave solution", color="grey", linewidth=0.8)
    plt.plot(t_fd, p_pred_t, label="PINN prediction", color="green", linewidth=0.8)
    plt.plot(t_fd, p_mendousse, label="Mendousse solution", color="blue", linewidth=0.8)
    plt.xlabel("t [s]")
    plt.ylabel("Pressure [mPa]")
    plt.legend()
    plt.title(f"K-Wave vs PINN at Step {i}, x={x_trial:.4f} m")

    plt.tight_layout()
    plt.show()

def plot_2d_fixed_t(x_fd, p_pred_x, p_fd_line, i, t_trial):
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

def plot_3d(X3, T3, P_true_3d, P_pred_3d, i, label='p'):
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
    plt.show()

def load_mat_file(Nt, Nx):
    with h5py.File(
        f"data/1d_kWave_Nt_{Nt}_Nx_{Nx}.mat", "r"
    ) as f:
        p_fd = np.array(f["sensor_data"]["p"]).T
        u_fd = np.array(f["sensor_data"]["ux"]).T
        rho_fd = np.array(f["sensor_data"]["rho"]).T
    return p_fd, u_fd, rho_fd

def mat_to_excel(Nt, Nx, excel_path=None):
    """
    Convert a single .mat file to an .xlsx Excel file.
    
    Parameters
    ----------
    mat_path : str
        Path to the .mat file.
    excel_path : str or None
        Output Excel path; if None, use same name as .mat with .xlsx extension.
    """
    if excel_path is None:
        base, _ = os.path.splitext(f"data/1d_kWave_Nt_{Nt}_Nx_{Nx}.mat")
        excel_path = base + ".xlsx"

    # Load all variables from the .mat file
    p_fd, u_fd, rho_fd = load_mat_file(Nt, Nx)  # dict: variable_name -> numpy array

    # Keep only user variables (skip internal keys like '__header__', etc.)
    mat_data = {
        "p_fd": p_fd,
        "u_fd": u_fd,
        "rho_fd": rho_fd
    }

    excel_path = f'data/1d_kWave_Nt_{Nt}_Nx_{Nx}.xlsx'
    
    with pd.ExcelWriter(excel_path) as writer:
        for var_name, value in mat_data.items():
            # Try to coerce each variable into a 2D structure for Excel
            arr = value

            # If it's more than 2D, reshape/flatten last dims
            if arr.ndim > 2:
                arr = arr.reshape(arr.shape[0], -1)

            # If it's 1D, turn into a column
            if arr.ndim == 1:
                df = pd.DataFrame({var_name: arr})
            else:
                # For 2D or reshaped data, create a DataFrame directly
                df = pd.DataFrame(arr)

            # Write each variable into its own sheet
            sheet_name = var_name[:31]  # Excel sheet name limit
            df.to_excel(writer, sheet_name=sheet_name, index=False)

    print(f"Saved Excel file to: {excel_path}")

if __name__ == "__main__":
    mat_to_excel(300, 65)