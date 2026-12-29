import numpy as np
import torch
import matplotlib.pyplot as plt
import h5py
import json
import os
import gc
from pathlib import Path
from matplotlib.colors import TwoSlopeNorm, LinearSegmentedColormap


# def plot_2d_all_models(p_mendousse, t_fd, p_pred_t, p_fd_line, c0_2rho_pinn, c0_2rho_kwave, i, x_trial, save=False, save_path=None):  
#     # p_fd_line = p_fd_line.detach().cpu().numpy().flatten() if torch.is_tensor(p_fd_line) else np.array(p_fd_line).flatten()
#     # p_pred_t = p_pred_t.detach().cpu().numpy().flatten() if torch.is_tensor(p_pred_t) else np.array(p_pred_t).flatten()

#     plt.figure(figsize=(9,4))
    
#     fig, axes = plt.subplots(1, 2, figsize=(9, 4), sharex=True, sharey=True)

#     # plotting K-Wave, PINN and mendousse solutions
#     axes[0].plot(t_fd, p_fd_line, label="K-Wave pressure", color="red", linewidth=0.8)
#     axes[0].plot(t_fd, p_pred_t, label="PINN pressure", color="blue", linewidth=0.8)
#     # axes[0].plot(t_fd, p_mendousse, label="Mendousse solution", color="black", linestyle="--", linewidth=0.8)
#     axes[0].plot(t_fd, c0_2rho_pinn, label="PINN c0^2*rho", color="green", linestyle="-.", linewidth=0.8)
#     axes[0].plot(t_fd, c0_2rho_kwave, label="K-Wave c0^2*rho", color="red", linestyle="-.", linewidth=0.8)
#     axes[0].set_xlabel("t [s]")
#     axes[0].set_ylabel("Pressure [mPa]")
#     axes[0].legend()
#     axes[0].set_title(f"K-Wave vs PINN at Step {i}")

#     # plotting difference of KWave solution, PINN solution between the mendousse solution
#     axes[1].axhline(0.0, color='black', linestyle='--', linewidth=0.8)
#     axes[1].plot(t_fd, p_mendousse - p_fd_line, label="K-Wave solution", color="red", linewidth=0.8)
#     axes[1].plot(t_fd, p_mendousse - p_pred_t, label="PINN prediction", color="blue", linewidth=0.8)
#     axes[1].set_xlabel("t [s]")
#     axes[1].set_ylabel("Pressure $p$ [mPa]")
#     axes[1].legend()
#     axes[1].set_title(f"Difference from mendousse at Step {i}")

#     plt.tight_layout()
    
#     if save_path is not None:
#         save_path = save_path.replace(".png", "_p.png")
#         plt.savefig(save_path, dpi=300)
#     else: 
#         plt.show()
    
#     plt.close(fig)

def plot_2d_pinn_local(t_fd, p_pred_t, i, check_x_point, save_path=None):
    plt.figure(figsize=(9,4))

    plt.plot(t_fd, p_pred_t, label="PINN prediction", color="blue", linewidth=0.8)
    plt.xlabel("t [s]")
    plt.ylabel("Pressure [mPa]")
    plt.legend()
    plt.title(f"PINN prediction at Step {i}, point {check_x_point}")

    plt.tight_layout()

    if save_path is not None:
        plt.savefig(save_path, dpi=300)
    else:
        plt.show()

def plot_2d_all_models(p_mendousse, t_fd, p_pred_t, p_fd_line, i, check_x_point, save_path=None):      
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), sharex=True, sharey=True)

    # plotting K-Wave, PINN and mendousse solutions
    axes[0].plot(t_fd, p_fd_line, label="K-Wave pressure", color="red", linewidth=0.8)
    axes[0].plot(t_fd, p_pred_t, label="PINN pressure", color="blue", linewidth=0.8)
    axes[0].plot(t_fd, p_mendousse, label="Mendousse solution", color="black", linestyle="--", linewidth=0.8)
    axes[0].set_ylabel("Pressure [mPa]")
    axes[0].legend()
    axes[0].set_title(f"K-Wave vs PINN at Step {i}, point {check_x_point}")

    # plotting difference of KWave solution, PINN solution between the mendousse solution
    axes[1].axhline(0.0, color='black', linestyle='--', linewidth=0.8)
    axes[1].plot(t_fd, p_mendousse - p_pred_t, label="PINN prediction", color="blue", linewidth=0.8)
    axes[1].set_xlabel("t [s]")
    axes[1].set_ylabel("Pressure $p$ [mPa]")
    axes[1].legend()
    axes[1].set_title(f"Difference from exact solution")

    plt.tight_layout()
    
    if save_path is not None:
        save_path = save_path.replace(".png", "_p.png")
        plt.savefig(save_path, dpi=300)
    else: 
        plt.show()

def compare_pressure_pinn_k_wave(p_mendousse, t_fd, p_pred_t, p_fd_line, c0_2rho_pinn, c0_2rho_kwave, i, save_path=None):  
    plt.figure(figsize=(9,4))

    # plotting K-Wave, PINN and mendousse solutions
    plt.plot(t_fd, p_fd_line, label="K-Wave pressure", color="red", linewidth=0.8)
    plt.plot(t_fd, p_pred_t, label="PINN pressure", color="blue", linewidth=0.8)
    # axes[0].plot(t_fd, p_mendousse, label="Mendousse solution", color="black", linestyle="--", linewidth=0.8)
    plt.plot(t_fd, c0_2rho_pinn, label="PINN c0^2*rho", color="green", linestyle="-.", linewidth=0.8)
    plt.plot(t_fd, c0_2rho_kwave, label="K-Wave c0^2*rho", color="red", linestyle="-.", linewidth=0.8)
    plt.xlabel("t [s]")
    plt.ylabel("Pressure [mPa]")
    plt.legend()
    plt.title(f"Check r3")

    plt.tight_layout()
    
    if save_path is not None:
        save_path = save_path.replace(".png", "_p.png")
        plt.savefig(save_path, dpi=300)
    else: 
        plt.show()
    
def plot_2d_u_rho(t_fd, u_pred_t, u_fd_line, rho_pred_t, rho_fd_line, i, check_x_point, save_path=None):  
    # p_fd_line = p_fd_line.detach().cpu().numpy().flatten() if torch.is_tensor(p_fd_line) else np.array(p_fd_line).flatten()
    # p_pred_t = p_pred_t.detach().cpu().numpy().flatten() if torch.is_tensor(p_pred_t) else np.array(p_pred_t).flatten()
    
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), sharex=True)

    # plotting K-Wave, PINN and mendousse solutions
    axes[0].plot(t_fd, u_fd_line, label="K-Wave solution", color="red", linewidth=0.8)
    axes[0].plot(t_fd, u_pred_t, label="PINN prediction", color="blue", linewidth=0.8)
    axes[0].set_xlabel("t [s]")
    axes[0].set_ylabel(r"Velocity $u$ [$\mathrm{m\,s^{-1}}$]")
    axes[0].legend()
    axes[0].set_title(f"K-Wave vs PINN at x coordinate {check_x_point}, Step {i},")

    # plotting difference of KWave solution, PINN solution between the mendousse solution
    axes[1].axhline(0.0, color='black', linestyle='--', linewidth=0.8)
    axes[1].plot(t_fd, rho_fd_line, label="K-Wave solution", color="red", linewidth=0.8)
    axes[1].plot(t_fd, rho_pred_t, label="PINN prediction", color="blue", linewidth=0.8)
    axes[1].set_xlabel("t [s]")
    axes[1].set_ylabel(r"Density $\rho$ [$\mathrm{kg\,m^{-3}}$]")
    axes[1].legend()
    axes[1].set_title(f"Difference from exact solution")

    plt.tight_layout()
    
    if save_path is not None:
        save_path = save_path.replace(".png", "_u_rho.png")
        plt.savefig(save_path, dpi=300)
    else: 
        plt.show()

    plt.close(fig)

def plot_2d_u_rho_p(t_fd, u_pred_t, u_kwave, rho_pred_t, rho_kwave, p_pred_t, p_kwave, i, time_sampling_ratio, t_sampling_min, t_sampling_max, check_x_point, t_mid=True, save_path=None):  
    # p_fd_line = p_fd_line.detach().cpu().numpy().flatten() if torch.is_tensor(p_fd_line) else np.array(p_fd_line).flatten()
    # p_pred_t = p_pred_t.detach().cpu().numpy().flatten() if torch.is_tensor(p_pred_t) else np.array(p_pred_t).flatten()
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharex=True)

    if t_sampling_max is not None:
        mask = t_fd <= t_sampling_max
    else:
        mask = np.ones(len(t_fd), dtype=bool)

    # plotting K-Wave, PINN and mendousse solutions
    axes[0].plot(t_fd[mask], u_kwave[mask], label="K-Wave solution", color="red", linewidth=0.8)
    axes[0].plot(t_fd[mask], u_pred_t[mask], label="PINN prediction", color="blue", linewidth=0.8)
    axes[0].set_xlabel("Time [s]", fontsize=12)
    axes[0].set_ylabel(r"Velocity $u$ [$\mathrm{m\,s^{-1}}$]", fontsize=12)
    # axes[0].legend()

    # plotting difference of KWave solution, PINN solution between the mendousse solution
    axes[1].plot(t_fd[mask], rho_kwave[mask], label="K-Wave solution", color="red", linewidth=0.8)
    axes[1].plot(t_fd[mask], rho_pred_t[mask], label="PINN prediction", color="blue", linewidth=0.8)
    axes[1].set_xlabel("Time [s]", fontsize=12)
    axes[1].set_ylabel(r"Density $\rho$ [$\mathrm{kg\,m^{-3}}$]", fontsize=12)
    # axes[1].legend()
    # axes[1].set_title(f"Difference from exact solution")

    axes[2].plot(t_fd[mask], p_kwave[mask], label="K-Wave solution", color="red", linewidth=0.8)
    axes[2].plot(t_fd[mask], p_pred_t[mask], label="PINN prediction", color="blue", linewidth=0.8)
    axes[2].set_xlabel("Time [s]", fontsize=12)
    axes[2].set_ylabel(r"Pressure $p$ [$\mathrm{Pa}$]", fontsize=12)
    axes[2].legend()
    # axes[2].set_title(f"Difference from exact solution")

    if t_sampling_max is not None:
        for ax in axes:
            ax.axvspan(
                t_sampling_max,
                t_fd[-1],
                color="grey",
                alpha=0.3
            )
            
    if t_mid:
        t_mid = t_fd[int(len(t_fd) * time_sampling_ratio)]

        if t_sampling_max is not None and t_sampling_min is not None:
            for ax in axes:
                ax.axvline(
                    x=t_mid, 
                    color='black', 
                    linestyle=':', 
                    linewidth=1.2, 
                )
                ax.axvspan(
                    t_sampling_min,
                    t_sampling_max,
                    color='orange',
                    alpha=0.2,  
                )
        else: 
            for ax in axes:
                ax.axvline(
                    x=t_mid, 
                    color='black', 
                    linestyle=':',  
                    linewidth=1.2, 
                )

    # plt.suptitle(f"PINN and K-Wave Predictions at x-Grid Point {check_x_point}, Training Step {i}")
    plt.tight_layout()
    # plt.xlim(t_sampling_min, t_sampling_max)
    
    if save_path is not None:
        plt.savefig(save_path, dpi=300)
        print(f"Saved figure at {save_path} successfully.")
    else: 
        plt.show()

    plt.close(fig)

def plot_3_x_points(data_list, time_sampling_ratio, t_sampling_min, t_sampling_max, step, save_path=None):
    fig, axes = plt.subplots(6, 3, figsize=(15, 18), sharex=True)

    label_fontsize = 16
    tick_fontsize = 14
    legend_fontsize = 14

    for col, data in enumerate(data_list):
        t_fd, u_pred_t, u_kwave, rho_pred_t, rho_kwave, p_pred_t, p_kwave, check_x_point = data

        if t_sampling_max is not None:
            mask = t_fd <= t_sampling_max
        else:
            mask = np.ones(len(t_fd), dtype=bool)

        # Velocity
        axes[0, col].plot(t_fd[mask], u_kwave[mask], label="k-Wave reference", color="red", linewidth=0.8)
        axes[0, col].plot(t_fd[mask], u_pred_t[mask], label="PINN prediction", color="blue", linewidth=0.8)
        axes[1, col].plot(t_fd[mask], (u_pred_t - u_kwave)[mask], color="black", linewidth=0.8, label="Error" if col == 2 else None)

        # Density
        axes[2, col].plot(t_fd[mask], rho_kwave[mask], label="k-Wave reference", color="red", linewidth=0.8)
        axes[2, col].plot(t_fd[mask], rho_pred_t[mask], label="PINN prediction", color="blue", linewidth=0.8)
        axes[3, col].plot(t_fd[mask], (rho_pred_t - rho_kwave)[mask], color="black", linewidth=0.8)

        # Pressure
        axes[4, col].plot(t_fd[mask], p_kwave[mask], label="k-Wave reference", color="red", linewidth=0.8)
        axes[4, col].plot(t_fd[mask], p_pred_t[mask], label="PINN prediction", color="blue", linewidth=0.8)
        axes[5, col].plot(t_fd[mask], (p_pred_t - p_kwave)[mask], color="black", linewidth=0.8)

        # # Vertical reference line
        # for ax in axes[:, col]:
        #     ax.axvline(7.5e-06, color="black", linestyle="--", linewidth=0.8)

        # Shade the region beyond the sampling maximum
        if t_sampling_max is not None:
            for ax in axes[:, col]:
                ax.axvspan(t_sampling_max, t_fd[-1], color="grey", alpha=0.3)

        # Shade the PDE sampling region
        if t_sampling_min is not None and t_sampling_max is not None:
            for ax in axes[:, col]:
                ax.axvspan(t_sampling_min, t_sampling_max, color="orange", alpha=0.2)

        axes[0, col].set_title(f"x-grid point {check_x_point}", fontsize=16, pad=10)

    # Axis labels
    axes[0, 0].set_ylabel(r"Velocity $u$ [$\mathrm{m\,s^{-1}}$]", fontsize=label_fontsize)
    axes[1, 0].set_ylabel(r"Velocity error [$\mathrm{m\,s^{-1}}$]", fontsize=label_fontsize)
    axes[2, 0].set_ylabel(r"Density $\rho$ [$\mathrm{kg\,m^{-3}}$]", fontsize=label_fontsize)
    axes[3, 0].set_ylabel(r"Density error [$\mathrm{kg\,m^{-3}}$]", fontsize=label_fontsize)
    axes[4, 0].set_ylabel(r"Pressure $p$ [MPa]", fontsize=label_fontsize)
    axes[5, 0].set_ylabel(r"Pressure error [MPa]", fontsize=label_fontsize)

    # for col in range(3):
    #     axes[5, col].set_xlabel("Time (s)", fontsize=label_fontsize)
    #     for pred_row, error_row in [(0, 1), (2, 3), (4, 5)]:
    #         y_min = min(axes[pred_row, col].get_ylim()[0], axes[error_row, col].get_ylim()[0])
    #         y_max = max(axes[pred_row, col].get_ylim()[1], axes[error_row, col].get_ylim()[1])
    #         axes[pred_row, col].set_ylim(y_min, y_max)
    #         axes[error_row, col].set_ylim(y_min, y_max)

    # Zero-error reference lines
    for row in [1, 3, 5]:
        for col in range(3):
            axes[row, col].axhline(0, color="gray", linestyle="--", linewidth=0.7)

    for ax in axes.flat:
        ax.tick_params(axis="both", labelsize=tick_fontsize)

    axes[0, 2].legend(fontsize=legend_fontsize, loc="upper right")
    axes[1, 2].legend(fontsize=legend_fontsize, loc="upper right")

    for row in range(6):
        y_min = min(axes[row, col].get_ylim()[0] for col in range(3))
        y_max = max(axes[row, col].get_ylim()[1] for col in range(3))

        for col in range(3):
            axes[row, col].set_ylim(y_min, y_max)
            
    plt.tight_layout()

    if save_path is not None:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"Saved figure at {save_path} successfully.")
    else:
        plt.show()

    plt.close(fig)

def plot_5_x_points(data_list, time_sampling_ratio, t_sampling_min, t_sampling_max, step, save_path=None):
    fig, axes = plt.subplots(3, 5, figsize=(25, 10), sharex=True)

    label_fontsize = 14
    tick_fontsize = 12
    legend_fontsize = 12

    for col, data in enumerate(data_list):
        t_fd, u_pred_t, u_kwave, rho_pred_t, rho_kwave, p_pred_t, p_kwave, check_x_point = data

        if t_sampling_max is not None:
            mask = t_fd <= t_sampling_max
        else:
            mask = np.ones(len(t_fd), dtype=bool)

        axes[0, col].plot(t_fd[mask], u_kwave[mask], label="K-Wave solution", color="red", linewidth=0.8)
        axes[0, col].plot(t_fd[mask], u_pred_t[mask], label="PINN prediction", color="blue", linewidth=0.8)

        axes[1, col].plot(t_fd[mask], rho_kwave[mask], label="K-Wave solution", color="red", linewidth=0.8)
        axes[1, col].plot(t_fd[mask], rho_pred_t[mask], label="PINN prediction", color="blue", linewidth=0.8)

        axes[2, col].plot(t_fd[mask], p_kwave[mask], label="K-Wave solution", color="red", linewidth=0.8)
        axes[2, col].plot(t_fd[mask], p_pred_t[mask], label="PINN prediction", color="blue", linewidth=0.8)

        if t_sampling_max is not None:
            for ax in axes[:, col]:
                ax.axvspan(t_sampling_max, t_fd[-1], color="grey", alpha=0.3)

        if t_sampling_min is not None and t_sampling_max is not None:
            for ax in axes[:, col]:
                ax.axvspan(t_sampling_min, t_sampling_max, color="orange", alpha=0.2)

        axes[0, col].set_title(f"x-grid point {check_x_point}", fontsize=16, pad=10)

    for col in range(5):
        axes[2, col].set_xlabel("t [s]", fontsize=label_fontsize)

    axes[0, 0].set_ylabel(r"Velocity $u$ [$\mathrm{m\,s^{-1}}$]", fontsize=label_fontsize)
    axes[1, 0].set_ylabel(r"Density $\rho$ [$\mathrm{kg\,m^{-3}}$]", fontsize=label_fontsize)
    axes[2, 0].set_ylabel(r"Pressure $p$ [$\mathrm{MPa}$]", fontsize=label_fontsize)

    for ax in axes[:, col]:
        ax.axvline(7.5e-06,color="black",linestyle="--",linewidth=0.8)

    for ax in axes.flat:
        ax.tick_params(axis="both", labelsize=tick_fontsize)

    axes[0, 4].legend(fontsize=legend_fontsize, loc="upper right")

    plt.tight_layout()

    if save_path is not None:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"Saved figure at {save_path} successfully.")
    else:
        plt.show()

    plt.close(fig)

def plot_5_x_points_p(data_list, time_sampling_ratio, t_sampling_min, t_sampling_max, step, save_path=None):
    fig, axes = plt.subplots(5, 2, figsize=(12, 20), sharex=True, sharey=True)

    label_fontsize = 14
    tick_fontsize = 12
    legend_fontsize = 12

    for row, data in enumerate(data_list):
        t_fd, p_pred_t, p_kwave, check_x_point = data

        if t_sampling_max is not None:
            mask = t_fd <= t_sampling_max
        else:
            mask = np.ones(len(t_fd), dtype=bool)

        p_pred_mpa = p_pred_t
        p_kwave_mpa = p_kwave
        p_diff_mpa = p_kwave_mpa - p_pred_mpa

        axes[row, 0].plot(t_fd[mask], p_kwave_mpa[mask], label="Analytical solution", color="red", linewidth=0.8)
        axes[row, 0].plot(t_fd[mask], p_pred_mpa[mask], label="PINN prediction", color="blue", linewidth=0.8)

        axes[row, 1].plot(t_fd[mask], p_diff_mpa[mask], color="blue", linewidth=0.8)
        axes[row, 1].axhline(0, color="black", linestyle="--", linewidth=0.8)

        if t_sampling_max is not None:
            for ax in axes[row, :]:
                ax.axvspan(t_sampling_max, t_fd[-1], color="grey", alpha=0.3)

        if t_sampling_min is not None and t_sampling_max is not None:
            for ax in axes[row, :]:
                ax.axvspan(t_sampling_min, t_sampling_max, color="orange", alpha=0.2)

        axes[row, 0].set_title(f"x-grid point {check_x_point}", fontsize=16, pad=10)
        axes[row, 1].set_title("Pressure prediction error", fontsize=16, pad=10)

    for row in range(5):
        axes[row, 0].set_ylabel(r"Pressure $p$ [$\mathrm{MPa}$]", fontsize=label_fontsize)
        axes[row, 1].set_ylabel(r"Difference [$\mathrm{MPa}$]", fontsize=label_fontsize)

    axes[4, 0].set_xlabel("t [s]", fontsize=label_fontsize)
    axes[4, 1].set_xlabel("t [s]", fontsize=label_fontsize)

    for ax in axes.flat:
        ax.axvline(7.5e-06, color="black", linestyle="--", linewidth=0.8)
        ax.set_ylim(top=1.05e7)
        
    for ax in axes.flat:
        ax.tick_params(axis="both", labelsize=tick_fontsize)

    axes[0, 1].legend(fontsize=legend_fontsize, loc="upper right")

    plt.tight_layout()

    if save_path is not None:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"Saved figure at {save_path} successfully.")
    else:
        plt.show()

    plt.close(fig)

def plot_2d_p(t_fd, p_pred_t, p_kwave, i, time_sampling_ratio, t_sampling_min, t_sampling_max, check_x_point, save_path=None):
    fig, ax = plt.subplots(figsize=(5, 4))

    # Plot K-Wave and PINN solutions
    ax.plot(t_fd, p_kwave, label="K-Wave solution",
            color="red", linewidth=0.8)
    ax.plot(t_fd, p_pred_t, label="PINN prediction",
            color="blue", linewidth=0.8)

    ax.set_xlabel("t [s]")
    ax.set_ylabel(r"Pressure $p$ [$\mathrm{mPa}$]")
    ax.legend()

    t_mid = t_fd[int(len(t_fd) * time_sampling_ratio)]

    ax.axvline(
        x=t_mid,
        color="black",
        linestyle=":",
        linewidth=1.2,
    )

    if t_sampling_min is not None and t_sampling_max is not None:
        ax.axvspan(
            t_sampling_min,
            t_sampling_max,
            color="orange",
            alpha=0.2,
        )

    fig.suptitle(
        f"K-Wave vs PINN at x coordinate {check_x_point}, Step {i}"
    )
    fig.tight_layout()

    if save_path is not None:
        fig.savefig(save_path, dpi=300)
        print(f"Saved figure at {save_path} successfully.")
    else:
        plt.show()

    plt.close(fig)

def plot_2d_p_no_data(t_fd, p_pred_t, i, t_sampling_min, t_sampling_max, check_x_point, save_path=None):
    fig, ax = plt.subplots(figsize=(5, 4))

    # Plot PINN solutions
    ax.plot(t_fd, p_pred_t, label="PINN prediction",
            color="blue", linewidth=0.8)

    ax.set_xlabel("t [s]")
    ax.set_ylabel(r"Pressure $p$ [$\mathrm{mPa}$]")
    ax.legend()

    if t_sampling_min is not None and t_sampling_max is not None:
        ax.axvspan(
            t_sampling_min,
            t_sampling_max,
            color="orange",
            alpha=0.2,
        )

    fig.suptitle(
        f"K-Wave vs PINN at x coordinate {check_x_point}, Step {i}"
    )
    fig.tight_layout()

    if save_path is not None:
        fig.savefig(save_path, dpi=300)
        print(f"Saved figure at {save_path} successfully.")
    else:
        plt.show()

    plt.close(fig)

def plot_2d_u_rho_p_fixed_t(x_fd, u_pred_x, u_kwave, rho_pred_x, rho_kwave, p_pred_x, p_kwave, i, check_t_point, save_path=None):  
    '''full spatial domain with fixed t coordinate''' 
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharex=True)

    # plotting K-Wave, PINN and mendousse solutions
    axes[0].plot(x_fd, u_kwave, label="K-Wave solution", color="red", linewidth=0.8)
    axes[0].plot(x_fd, u_pred_x, label="PINN prediction", color="blue", linewidth=0.8)
    axes[0].set_xlabel("x [m]")
    axes[0].set_ylabel(r"Velocity $u$ [$\mathrm{m\,s^{-1}}$]")
    axes[0].legend()

    # plotting difference of KWave solution, PINN solution between the mendousse solution
    axes[1].plot(x_fd, rho_kwave, label="K-Wave solution", color="red", linewidth=0.8)
    axes[1].plot(x_fd, rho_pred_x, label="PINN prediction", color="blue", linewidth=0.8)
    axes[1].set_xlabel("x [m]")
    axes[1].set_ylabel(r"Density $\rho$ [$\mathrm{kg\,m^{-3}}$]")
    axes[1].legend()
    # axes[1].set_title(f"Difference from exact solution")

    axes[2].plot(x_fd, p_kwave, label="K-Wave solution", color="red", linewidth=0.8)
    axes[2].plot(x_fd, p_pred_x, label="PINN prediction", color="blue", linewidth=0.8)
    axes[2].set_xlabel("x [m]")
    axes[2].set_ylabel(r"Pressure $p$ [$\mathrm{mPa}$]")
    axes[2].legend()
    # axes[2].set_title(f"Difference from exact solution")

    # plt.suptitle(f"K-Wave vs PINN at t coordinate {check_t_point}, Step {i}")
    plt.tight_layout()
    
    if save_path is not None:
        plt.savefig(save_path, dpi=300)
        print(f"Saved figure at {save_path} successfully.")
    else: 
        plt.show()

    # plt.close(fig)

def plot_3_t_points(data_list, step, save_path=None):
    fig, axes = plt.subplots(6, 3, figsize=(15, 18), sharex=True)
    label_fontsize = 14
    tick_fontsize = 11
    legend_fontsize = 11

    for col, data in enumerate(data_list):
        x_fd, u_pred_x, u_kwave, rho_pred_x, rho_kwave, p_pred_x, p_kwave, check_t_point = data

        # Velocity: prediction and reference
        axes[0, col].plot(x_fd, u_kwave, label="k-Wave reference", color="red", linewidth=0.8)
        axes[0, col].plot(x_fd, u_pred_x, label="PINN prediction", color="blue", linewidth=0.8)
        axes[1, col].plot(x_fd, u_pred_x - u_kwave, color="black", linewidth=0.8, label="Error" if col == 2 else None)
        axes[0, col].set_title(f"t-grid point {check_t_point:,}", fontsize=14, pad=8)

        # Density: prediction and reference
        axes[2, col].plot(x_fd, rho_kwave, label="k-Wave reference", color="red", linewidth=0.8)
        axes[2, col].plot(x_fd, rho_pred_x, label="PINN prediction", color="blue", linewidth=0.8)
        axes[3, col].plot(x_fd, rho_pred_x - rho_kwave, color="black", linewidth=0.8)

        # Pressure: prediction and reference
        axes[4, col].plot(x_fd, p_kwave, label="k-Wave reference", color="red", linewidth=0.8)
        axes[4, col].plot(x_fd, p_pred_x, label="PINN prediction", color="blue", linewidth=0.8)
        axes[5, col].plot(x_fd, p_pred_x - p_kwave, color="black", linewidth=0.8)

    # Axis labels
    row_labels = [
        r"Velocity $u$ [$\mathrm{m\,s^{-1}}$]",
        r"Velocity error [$\mathrm{m\,s^{-1}}$]",
        r"Density $\rho$ [$\mathrm{kg\,m^{-3}}$]",
        r"Density error [$\mathrm{kg\,m^{-3}}$]",
        r"Pressure $p$ [MPa]",
        r"Pressure error [MPa]"
    ]

    for row, label in enumerate(row_labels):
        axes[row, 0].set_ylabel(label, fontsize=label_fontsize)

    for col in range(3):
        axes[5, col].set_xlabel("Spatial coordinate (m)", fontsize=label_fontsize)

    for ax in axes.flat:
        ax.tick_params(axis="both", labelsize=tick_fontsize)

    # Zero lines help interpret the pointwise errors
    for row in [1, 3, 5]:
        for col in range(3):
            axes[row, col].axhline(0, color="gray", linestyle="--", linewidth=0.7)

    axes[0, 2].legend(fontsize=legend_fontsize, loc="upper right")
    axes[1, 2].legend(fontsize=legend_fontsize, loc="upper right")

    for row in range(6):
        y_min = min(axes[row, col].get_ylim()[0] for col in range(3))
        y_max = max(axes[row, col].get_ylim()[1] for col in range(3))

        for col in range(3):
            axes[row, col].set_ylim(y_min, y_max)

    plt.tight_layout()

    if save_path is not None:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"Saved figure at {save_path} successfully.")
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

def plot_2d_pinn(p_mendousse, t_fd, p_pred_t, i, check_x_point, save=False, save_path=None, label='p'):  

    fig, axes = plt.subplots(2, 1, figsize=(8,6), sharex=True, sharey=True)

    # plotting K-Wave, PINN and exact solutions
    axes[0].plot(t_fd, p_pred_t, label="PINN prediction", color="blue", linewidth=0.8)
    axes[0].plot(t_fd, p_mendousse, label="Exact solution", color="black", linestyle="--", linewidth=0.8)
    axes[0].set_xlabel("t [s]")
    if label == 'p':
        axes[0].set_ylabel("Pressure [mPa]")
    elif label == 'u':
        axes[0].set_ylabel(r"Velocity $u$ [$\mathrm{m\,s^{-1}}$]")
    elif label == 'rho':
        axes[0].set_ylabel(r"Density $\rho$ [$\mathrm{kg\,m^{-3}}$]")
    elif label == 'r3':
        axes[0].set_ylabel(r"Residual $r_3$")

    axes[0].legend()
    axes[0].set_title(f"K-Wave vs PINN at Step {i}, point {check_x_point}")
    axes[0].axvline(x=25e-6, linestyle='--', color='red', linewidth=1)

    # plotting difference of KWave solution, PINN solution between the exact solution
    axes[1].axhline(0.0, color='black', linestyle='--', linewidth=0.8)
    axes[1].plot(t_fd, p_mendousse - p_pred_t, label="PINN prediction", color="blue", linewidth=0.8)
    axes[1].set_xlabel("t [s]")
    if label == 'p':
        axes[1].set_ylabel("Pressure $p$ [mPa]")
    elif label == 'u':
        axes[1].set_ylabel(r"Velocity $u$ [$\mathrm{m\,s^{-1}}$]")
    elif label == 'rho':
        axes[1].set_ylabel(r"Density $\rho$ [$\mathrm{kg\,m^{-3}}$]")
    elif label == 'r3':
        axes[1].cla()

    axes[1].legend()
    axes[1].set_title(f"Difference from mendousse at Step {i}, point {check_x_point}")
    axes[1].axvline(x=25e-6, linestyle='--', color='red', linewidth=1)
    plt.tight_layout()
    
    if save_path is not None:
        plt.savefig(save_path, dpi=300)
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
    else: 
        plt.show()
    
    plt.close(fig)

def plot_2d_pinn_heatmap(X, T, p, i, save_path=None):
    # Plot pressure as a heatmap
    fig, ax = plt.subplots(figsize=(10, 6))

    pcm = ax.pcolormesh(
        X,
        T,
        p,
        cmap="coolwarm",
        shading="auto"
    )

    cbar = fig.colorbar(pcm, ax=ax)
    cbar.set_label("Pressure [Pa]", fontsize=14)

    ax.set_xlabel("x [m]", fontsize=14)
    ax.set_ylabel("t [s]", fontsize=14)
    ax.tick_params(axis="both", labelsize=12)

    ax.set_title(f"PINN Pressure Prediction (Step {i})", fontsize=16)

    fig.tight_layout()

    if save_path is not None:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print("Successfully saved plot at ", save_path)
    else:
        plt.show()

    plt.close(fig)

def plot_3d_u_rho_p(X, T, u, rho, p, i, save_path=None):
    fig = plt.figure(figsize=(18, 5))
    fig.suptitle(f"PINN Prediction at step {i}")

    # Velocity
    ax1 = fig.add_subplot(131, projection="3d")
    ax1.plot_surface(X, T, u, cmap="viridis", linewidth=0)
    ax1.set_xlabel("x [m]")
    ax1.set_ylabel("t [s]")
    ax1.set_zlabel(r"Velocity $u$ [$\mathrm{m\,s^{-1}}$]")

    # Density
    ax2 = fig.add_subplot(132, projection="3d")
    ax2.plot_surface(X, T, rho, cmap="viridis", linewidth=0)
    ax2.set_xlabel("x [m]")
    ax2.set_ylabel("t [s]")
    ax2.set_zlabel(r"Density $\rho$ [$\mathrm{kg\,m^{-3}}$]")

    # Pressure
    ax3 = fig.add_subplot(133, projection="3d")
    ax3.plot_surface(X, T, p, cmap="viridis", linewidth=0)
    ax3.set_xlabel("x [m]")
    ax3.set_ylabel("t [s]")
    ax3.set_zlabel("Pressure [mPa]")

    plt.tight_layout()

    if save_path is not None:
        save_path = save_path.replace(".png", "_3d.png")
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"Saved figure at {save_path} successfully.")
    else:
        plt.show()

    plt.close()

def plot_3d_p(X, T, p, i, save_path=None):
    fig = plt.figure(figsize=(10, 7))
    ax = fig.add_subplot(111, projection="3d")

    max_abs = np.max(np.abs(p))
    norm = TwoSlopeNorm(vmin=-max_abs, vcenter=0, vmax=max_abs)
    cmap = LinearSegmentedColormap.from_list("compressed_coolwarm", [(0.00, plt.cm.coolwarm(0.00)), (0.45, plt.cm.coolwarm(0.35)), (0.49, "white"), (0.51, "white"), (0.55, plt.cm.coolwarm(0.65)), (1.00, plt.cm.coolwarm(1.00))])
    
    surf = ax.plot_surface(X, T, p, cmap=cmap, norm=norm, antialiased=False, shade=False, rcount=1000, ccount=1000)

    ax.set_xlabel("x [m]")
    ax.set_ylabel("t [s]")
    ax.set_zlabel("Pressure [Pa]")
    ax.set_title(f"PINN Pressure Prediction at Step {i}")

    ax.view_init(elev=30, azim=0)

    fig.colorbar(surf, ax=ax, shrink=0.6, aspect=15, label="Pressure [Pa]")

    plt.tight_layout()

    if save_path is not None:
        save_path = save_path.replace(".png", "_3d.png")
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
    else:
        plt.show()

    plt.close()

def plot_3d_angles(X, T, p, i, save_path=None):
    fig = plt.figure(figsize=(16, 6))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 0.05], wspace=0.15)
    angles = [(30, -60), (30, 0)]
    max_abs = np.max(np.abs(p))
    norm = TwoSlopeNorm(vmin=-max_abs, vcenter=0, vmax=max_abs)
    cmap = LinearSegmentedColormap.from_list("compressed_coolwarm", [(0.00, plt.cm.coolwarm(0.00)), (0.45, plt.cm.coolwarm(0.35)), (0.49, "white"), (0.51, "white"), (0.55, plt.cm.coolwarm(0.65)), (1.00, plt.cm.coolwarm(1.00))])

    axes = []
    for j, (elev, azim) in enumerate(angles):
        ax = fig.add_subplot(gs[0, j], projection="3d")
        surf = ax.plot_surface(X, T, p, cmap=cmap, norm=norm, linewidth=0.1, edgecolor="k", antialiased=True, shade=False)
        ax.set_xlabel("x [m]")
        ax.set_ylabel("t [s]")
        ax.set_zlabel("Pressure [Pa]")
        ax.set_title(f"View {j+1}: elev={elev}°, azim={azim}°")
        ax.view_init(elev=elev, azim=azim)
        axes.append(ax)

    cax = fig.add_subplot(gs[0, 2])
    fig.colorbar(surf, cax=cax, label="Pressure [Pa]")
    fig.suptitle(f"PINN Pressure Prediction at Step {i}", fontsize=14)
    plt.tight_layout()

    if save_path is not None: 
        save_path = save_path.replace(".png", "_3views.png")
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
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

def smooth_ema(data, weight=0.9999):
    smoothed = np.zeros_like(data)
    last = data[0]

    for i, point in enumerate(data):
        smoothed_val = last * weight + (1 - weight) * point
        smoothed[i] = smoothed_val
        last = smoothed_val

    return smoothed

def plot_mse_u_rho_p(mse_u, mse_rho, mse_p, batch_size, log=None, pos_axvline=None, save_path=None): 
    fig, ax = plt.subplots(figsize=(8, 6))
    alpha = 0.7

    u_smoothed = smooth_ema(mse_u, weight=0.9)
    rho_smoothed = smooth_ema(mse_rho, weight=0.9)
    p_smoothed = smooth_ema(mse_p, weight=0.9)

    ax.plot(u_smoothed, color='blue', alpha=alpha)
    ax.plot(rho_smoothed, color='red', alpha=alpha)
    ax.plot(p_smoothed, color='orange', alpha=alpha)
    
    ax.plot(mse_u, label="u", color='blue', alpha=alpha)
    ax.plot(mse_rho, label="rho", color='red', alpha=alpha)
    ax.plot(mse_p, label="p", color='orange', alpha=alpha)

    ax.set_xlabel("Training Step")
    ax.set_ylabel("MSE")
    if log is None: 
        ax.set_ylim([0, 0.2])
    else: 
        ax.set_yscale("log")
        save_path = save_path.with_name(f"{save_path.stem}_log{save_path.suffix}") if save_path is not None else None
    ax.legend()
    ax.set_title(f"Training Curve, batch_size={batch_size}")

    if pos_axvline is not None:
        ax.axvline(x=pos_axvline, linestyle="--", linewidth=2)
    # ax.axhline(y=0.01, linestyle="--", linewidth=1, color="black")
    
    fig.tight_layout()

    if save_path is not None: 
        plt.savefig(save_path, dpi=300)
        print("Successfully saved plot at ", save_path)
    else: 
        plt.show()
    
    plt.close(fig)

def plot_mse_u_rho_p_smooth(mse_u, mse_rho, mse_p, batch_size, log=None, pos_axvline=None, save_path=None):
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharey=True)
    alpha = 0.7

    u_smoothed = smooth_ema(mse_u)
    rho_smoothed = smooth_ema(mse_rho)
    p_smoothed = smooth_ema(mse_p)

    ## Left figure: original curves
    ax = axes[0]
    ax.plot(mse_u, label="u", color="blue", alpha=alpha)
    ax.plot(mse_rho, label="rho", color="red", alpha=alpha)
    ax.plot(mse_p, label="p", color="orange", alpha=alpha)

    ax.set_xlabel("Training Step", fontsize=16)
    ax.set_ylabel("MSE", fontsize=16)

    if log is None:
        ax.set_ylim([0, 0.2])
    else:
        ax.set_yscale("log")

    ax.legend(fontsize=14)
    ax.tick_params(axis="both", labelsize=14)
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.5)
    ax.set_title(f"Original Training Curve, batch_size={batch_size}", fontsize=16)

    if pos_axvline is not None:
        ax.axvline(x=pos_axvline, linestyle="--", linewidth=2)

    ## Right figure: EMA-smoothed curves
    ax = axes[1]
    ax.plot(u_smoothed, label="u (EMA)", color="blue", alpha=alpha)
    ax.plot(rho_smoothed, label="rho (EMA)", color="red", alpha=alpha)
    ax.plot(p_smoothed, label="p (EMA)", color="orange", alpha=alpha)

    ax.set_xlabel("Training Step", fontsize=16)

    if log is None:
        ax.set_ylim([0, 0.2])
    else:
        ax.set_yscale("log")
        if save_path is not None:
            save_path = save_path.with_name(f"{save_path.stem}_log{save_path.suffix}")

    ax.legend(fontsize=14)
    ax.tick_params(axis="both", labelsize=14)
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.5)
    ax.set_title(f"EMA-Smoothed Training Curve, batch_size={batch_size}", fontsize=16)

    if pos_axvline is not None:
        ax.axvline(x=pos_axvline, linestyle="--", linewidth=2)

    fig.tight_layout()

    if save_path is not None:
        fig.savefig(save_path, dpi=300)
        print("Successfully saved plot at", save_path)
    else:
        plt.show()

    plt.close(fig)

def plot_mse_p(mse_p, batch_size, log=None, pos_axvline=None, save_path=None): 
    fig, ax = plt.subplots(figsize=(8, 6))
    alpha = 0.7

    p_smoothed = smooth_ema(mse_p)

    ax.plot(mse_p, label="p", color='orange', alpha=alpha)
    ax.plot(p_smoothed, color='grey', alpha=alpha)

    ax.set_xlabel("Training Step", fontsize=16)
    ax.set_ylabel("MSE", fontsize=16)
    if log is None: 
        ax.set_ylim([0, 0.2])
    else: 
        ax.set_yscale("log")
        save_path = save_path.with_name(f"{save_path.stem}_log{save_path.suffix}") if save_path is not None else None
    ax.legend()
    ax.tick_params(axis='both', labelsize=14)
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.5)
    ax.set_title(f"Training Curve, batch_size={batch_size}", fontsize=16)

    if pos_axvline is not None:
        ax.axvline(x=pos_axvline, linestyle="--", linewidth=2)
    # ax.axhline(y=0.01, linestyle="--", linewidth=1, color="black")
    
    fig.tight_layout()

    if save_path is not None: 
        plt.savefig(save_path, dpi=300)
        print("Successfully saved plot at ", save_path)
    else: 
        plt.show()
    plt.close(fig)


def plot_mse_p_smooth(mse_p, batch_size, log=None, pos_axvline=None, save_path=None):
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharey=True)
    alpha = 0.7

    p_smoothed = smooth_ema(mse_p)

    ## Left figure: original curve
    ax = axes[0]
    ax.plot(mse_p, label="p", color="orange", alpha=alpha)

    ax.set_xlabel("Training Step", fontsize=16)
    ax.set_ylabel("MSE", fontsize=16)

    if log is None:
        ax.set_ylim([0, 0.2])
    else:
        ax.set_yscale("log")

    ax.legend(fontsize=14)
    ax.tick_params(axis="both", labelsize=14)
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.5)
    ax.set_title(f"Original Training Curve, batch_size={batch_size}", fontsize=16)

    if pos_axvline is not None:
        ax.axvline(x=pos_axvline, linestyle="--", linewidth=2)

    ## Right figure: EMA-smoothed curve
    ax = axes[1]
    ax.plot(p_smoothed, label="p (EMA)", color="grey", alpha=alpha)

    ax.set_xlabel("Training Step", fontsize=16)

    if log is None:
        ax.set_ylim([0, 0.2])
    else:
        ax.set_yscale("log")
        if save_path is not None:
            save_path = save_path.with_name(
                f"{save_path.stem}_log{save_path.suffix}"
            )

    ax.legend(fontsize=14)
    ax.tick_params(axis="both", labelsize=14)
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.5)
    ax.set_title(f"EMA-Smoothed Training Curve, batch_size={batch_size}", fontsize=16)

    if pos_axvline is not None:
        ax.axvline(x=pos_axvline, linestyle="--", linewidth=2)

    fig.tight_layout()

    if save_path is not None:
        fig.savefig(save_path, dpi=300)
        print("Successfully saved plot at", save_path)
    else:
        plt.show()

    plt.close(fig)

def plot_mse_r1_r2_r3(mse_r1, mse_r2, mse_r3, batch_size, log=None, pos_axvline=None, save_path=None): 
    fig, ax = plt.subplots(figsize=(8, 6))
    alpha = 0.7

    ax.plot(mse_r1, label="r1", color='blue', alpha=alpha)
    ax.plot(mse_r2, label="r2", color='red', alpha=alpha)
    ax.plot(mse_r3, label="r3", color='green', alpha=alpha)

    ax.set_xlabel("Training Step")
    ax.set_ylabel("MSE")
    if log is None: 
        ax.set_ylim([0, 0.2])
    else: 
        ax.set_yscale("log")
        save_path = save_path.with_name(f"{save_path.stem}_log{save_path.suffix}") if save_path is not None else None
    ax.legend()
    ax.set_title(f"Training Curve, batch_size={batch_size}")

    if pos_axvline is not None:
        ax.axvline(x=pos_axvline, linestyle="--", linewidth=2)
    # ax.axhline(y=0.01, linestyle="--", linewidth=1, color="black")
    
    fig.tight_layout()

    if save_path is not None: 
        plt.savefig(save_path, dpi=300)
        print("Successfully saved plot at ", save_path)
    else: 
        plt.show()
    
    plt.close(fig)

def plot_mse_r1_r2_r3_smooth(mse_r1, mse_r2, mse_r3, batch_size, log=None, pos_axvline=None, save_path=None): 
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharey=True)
    alpha = 0.7

    # Left: original curves
    ax = axes[0]

    ax.plot(mse_r1, label="r1", color='blue', alpha=alpha)
    ax.plot(mse_r2, label="r2", color='red', alpha=alpha)
    ax.plot(mse_r3, label="r3", color='green', alpha=alpha)

    ax.set_xlabel("Training Step", fontsize=16)
    ax.set_ylabel("MSE", fontsize=16)

    if log is None: 
        ax.set_ylim([0, 0.2])
    else: 
        ax.set_yscale("log")

    ax.legend(fontsize=14)
    ax.set_title(f"Original Training Curve", fontsize=16)
    ax.tick_params(axis='both', labelsize=14)
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.5)

    if pos_axvline is not None:
        ax.axvline(x=pos_axvline, linestyle="--", linewidth=2)

    # ax.axhline(y=0.01, linestyle="--", linewidth=1, color="black")

    # Right: EMA-smoothed curves
    ax = axes[1]

    r1_smoothed = smooth_ema(mse_r1)
    r2_smoothed = smooth_ema(mse_r2)
    r3_smoothed = smooth_ema(mse_r3)

    ax.plot(r1_smoothed, label="r1", color='blue', alpha=alpha)
    ax.plot(r2_smoothed, label="r2", color='red', alpha=alpha)
    ax.plot(r3_smoothed, label="r3", color='green', alpha=alpha)

    ax.set_xlabel("Training Step", fontsize=16)
    ax.set_ylabel("MSE", fontsize=16)

    if log is None: 
        ax.set_ylim([0, 0.2])
    else: 
        ax.set_yscale("log")

    ax.legend(fontsize=14)
    ax.set_title(f"EMA-Smoothed Training Curve", fontsize=16)
    ax.tick_params(axis='both', labelsize=14)
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.5)

    if pos_axvline is not None:
        ax.axvline(x=pos_axvline, linestyle="--", linewidth=2)

    fig.tight_layout()

    if save_path is not None: 
        if log is not None:
            save_path = save_path.with_name(
                f"{save_path.stem}_log{save_path.suffix}"
            )

        plt.savefig(save_path, dpi=300)
        print("Successfully saved plot at ", save_path)
    else: 
        plt.show()
    
    plt.close(fig)

def plot_mse_r(mse_r, batch_size, log=None, pos_axvline=None, save_path=None): 
    fig, ax = plt.subplots(figsize=(8, 6))
    alpha = 0.7

    ax.plot(mse_r, label="r", color='orange', alpha=alpha)

    ax.set_xlabel("Training Step")
    ax.set_ylabel("MSE")
    if log is None: 
        ax.set_ylim([0, 0.2])
    else: 
        ax.set_yscale("log")
        save_path = save_path.with_name(f"{save_path.stem}_log{save_path.suffix}") if save_path is not None else None
    ax.legend()
    ax.set_title(f"Training Curve, batch_size={batch_size}")

    if pos_axvline is not None:
        ax.axvline(x=pos_axvline, linestyle="--", linewidth=2)
    ax.axhline(y=0.01, linestyle="--", linewidth=1, color="black")
    
    fig.tight_layout()

    if save_path is not None: 
        plt.savefig(save_path, dpi=300)
        print("Successfully saved plot at ", save_path)
    else: 
        plt.show()
    plt.close(fig)

def plot_mse_r_smooth(mse_r, batch_size, log=None, pos_axvline=None, save_path=None): 
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharey=True)
    alpha = 0.7

    # Left: original curve
    ax = axes[0]

    ax.plot(mse_r, label="r", color='orange', alpha=alpha)

    ax.set_xlabel("Training Step", fontsize=16)
    ax.set_ylabel("MSE", fontsize=16)

    if log:
        ax.set_yscale("log")

    ax.legend(fontsize=14)
    ax.set_title(f"Original Training Curve", fontsize=16)
    ax.tick_params(axis='both', labelsize=14)
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.5)

    if pos_axvline is not None:
        ax.axvline(x=pos_axvline, linestyle="--", linewidth=2)

    # ax.axhline(y=0.01, linestyle="--", linewidth=1, color="black")


    # Right: EMA-smoothed curve
    ax = axes[1]

    r_smoothed = smooth_ema(mse_r)

    ax.plot(r_smoothed, label="r", color='orange', alpha=alpha)

    ax.set_xlabel("Training Step", fontsize=16)
    ax.set_ylabel("MSE", fontsize=16)

    if log:
        ax.set_yscale("log")

    ax.legend(fontsize=14)
    ax.set_title(f"EMA-Smoothed Training Curve", fontsize=16)
    ax.tick_params(axis='both', labelsize=14)
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.5)

    if pos_axvline is not None:
        ax.axvline(x=pos_axvline, linestyle="--", linewidth=2)

    ax.axhline(y=0.01, linestyle="--", linewidth=1, color="black")


    fig.tight_layout()

    if save_path is not None: 
        if log is not None:
            save_path = save_path.with_name(
                f"{save_path.stem}_log{save_path.suffix}"
            )

        plt.savefig(save_path, dpi=300)
        print("Successfully saved plot at ", save_path)
    else: 
        plt.show()

    plt.close(fig)

def plot_3_curve_smooth(mse_test, mse_u, mse_rho, mse_p, mse_r1, mse_r2, mse_r3, batch_size, log=None, pos_axvline=None, save_path=None):
    fig, axes = plt.subplots(1, 3, figsize=(21, 6), sharey=True)
    alpha = 0.7

    # Calculate EMA-smoothed curves
    test_smoothed = smooth_ema(mse_test)

    u_smoothed = smooth_ema(mse_u)
    rho_smoothed = smooth_ema(mse_rho)
    p_smoothed = smooth_ema(mse_p)

    r1_smoothed = smooth_ema(mse_r1)
    r2_smoothed = smooth_ema(mse_r2)
    r3_smoothed = smooth_ema(mse_r3)

    # Left: EMA-smoothed total training loss
    ax = axes[0]
    ax.plot(test_smoothed, label="Training Loss", color="blue", alpha=alpha)

    ax.set_xlabel("Training Step", fontsize=16)
    ax.set_ylabel("MSE", fontsize=16)

    if log is None:
        ax.set_ylim([0, 0.2])
    else:
        ax.set_yscale("log")

    ax.legend(fontsize=14)
    ax.set_title("EMA-Smoothed Training Loss", fontsize=16)
    ax.tick_params(axis="both", labelsize=14)
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.5)

    if pos_axvline is not None:
        ax.axvline(x=pos_axvline, linestyle="--", linewidth=2)

    # Middle: EMA-smoothed MSE for u, rho, and p
    ax = axes[1]
    ax.plot(u_smoothed, label="u", color="blue", alpha=alpha)
    ax.plot(rho_smoothed, label="rho", color="red", alpha=alpha)
    ax.plot(p_smoothed, label="p", color="orange", alpha=alpha)

    ax.set_xlabel("Training Step", fontsize=16)

    if log is None:
        ax.set_ylim([0, 0.2])
    else:
        ax.set_yscale("log")

    ax.legend(fontsize=14)
    ax.set_title(r"EMA-Smoothed MSE for $u$, $\rho$, and $p$", fontsize=16)
    ax.tick_params(axis="both", labelsize=14)
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.5)

    if pos_axvline is not None:
        ax.axvline(x=pos_axvline, linestyle="--", linewidth=2)

    # Right: EMA-smoothed PDE residual MSE
    ax = axes[2]
    ax.plot(r1_smoothed, label="r1", color="blue", alpha=alpha)
    ax.plot(r2_smoothed, label="r2", color="red", alpha=alpha)
    ax.plot(r3_smoothed, label="r3", color="green", alpha=alpha)

    ax.set_xlabel("Training Step", fontsize=16)

    if log is None:
        ax.set_ylim([0, 0.2])
    else:
        ax.set_yscale("log")
        if save_path is not None:
            save_path = save_path.with_name(
                f"{save_path.stem}_log{save_path.suffix}"
            )

    ax.legend(fontsize=14)
    ax.set_title("EMA-Smoothed MSE of PDE Residuals", fontsize=16)
    ax.tick_params(axis="both", labelsize=14)
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.5)

    if pos_axvline is not None:
        ax.axvline(x=pos_axvline, linestyle="--", linewidth=2)

    # Overall figure title
    fig.suptitle(f"EMA-Smoothed Training Curves, batch_size={batch_size}", fontsize=18)
    fig.tight_layout()

    if save_path is not None:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
        print("Successfully saved plot at", save_path)
    else:
        plt.show()

    plt.close(fig)

# def plot_mse_r_src(mse_r, mse_r_src, batch_size, log=None, pos_axvline=None, save_path=None): 
#     fig, ax = plt.subplots(figsize=(8, 6))
#     alpha = 0.7

#     ax.plot(mse_r, label="MSE", color='blue', alpha=alpha)
#     ax.plot(mse_r_src, label="MSE_src", color='red', alpha=alpha)

#     ax.set_xlabel("Training Step")
#     ax.set_ylabel("MSE")
#     if log is None: 
#         ax.set_ylim([0, 0.2])
#     else: 
#         ax.set_yscale("log")
#         save_path = save_path.with_name(f"{save_path.stem}_log{save_path.suffix}") if save_path is not None else None
#     ax.legend()
#     ax.set_title(f"Training Curve, batch_size={batch_size}")

#     if pos_axvline is not None:
#         ax.axvline(x=pos_axvline, linestyle="--", linewidth=2)
#     ax.axhline(y=0.01, linestyle="--", linewidth=1, color="black")
    
#     fig.tight_layout()

#     if save_path is not None: 
#         plt.savefig(save_path, dpi=300)
#         print("Successfully saved plot at ", save_path)
#     else: 
#         plt.show()
#     plt.close(fig)

def plot_relative_error(rel_u, rel_rho, rel_p, batch_size, log=None, pos_axvline=None, save_path=None): 
    fig, ax = plt.subplots(figsize=(8, 6))
    alpha = 0.7

    ax.plot(rel_u, label="u", color='blue', alpha=alpha)
    ax.plot(rel_rho, label="rho", color='red', alpha=alpha)
    ax.plot(rel_p, label="p", color='orange', alpha=alpha)

    ax.set_xlabel("Training Step")
    ax.set_ylabel("relative error")
    if log is None:
        ax.set_ylim([0, 0.8])
    else: 
        ax.set_yscale("log")
        save_path = save_path.with_name(f"{save_path.stem}_log{save_path.suffix}") if save_path is not None else None
    ax.legend()
    ax.set_title(f"Training Curve, batch_size={batch_size}")

    if pos_axvline is not None:
        ax.axvline(x=pos_axvline, linestyle="--", linewidth=2)
    ax.axhline(y=0.01, linestyle="--", linewidth=1, color="black")
    
    fig.tight_layout()

    if save_path is not None: 
        plt.savefig(save_path, dpi=300)
        print("Successfully saved plot at ", save_path)
    else: 
        plt.show()
    
    plt.close(fig)

def plot_relative_error_smooth(rel_u, rel_rho, rel_p, batch_size, log=None, pos_axvline=None, save_path=None):
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharey=True)
    alpha = 0.7

    ## left figure: original curves
    ax = axes[0]

    ax.plot(rel_u, label="u", color='blue', alpha=alpha)
    ax.plot(rel_rho, label="rho", color='red', alpha=alpha)
    ax.plot(rel_p, label="p", color='orange', alpha=alpha)

    ax.set_xlabel("Training Step", fontsize=16)
    ax.set_ylabel("Relative error", fontsize=16)

    if log is None:
        ax.set_ylim([0, 0.8])
    else:
        ax.set_yscale("log")

    ax.legend(fontsize=14)
    ax.set_title(f"Original Training Curve", fontsize=16)
    ax.tick_params(axis='both', labelsize=14)
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.5)

    if pos_axvline is not None:
        ax.axvline(x=pos_axvline, linestyle="--", linewidth=2)

    ax.axhline(y=0.01, linestyle="--", linewidth=1, color="black")

    ## right figure: EMA-smoothed curves
    ax = axes[1]

    u_smoothed = smooth_ema(rel_u)
    rho_smoothed = smooth_ema(rel_rho)
    p_smoothed = smooth_ema(rel_p)

    ax.plot(u_smoothed, label="u", color='blue', alpha=alpha)
    ax.plot(rho_smoothed, label="rho", color='red', alpha=alpha)
    ax.plot(p_smoothed, label="p", color='orange', alpha=alpha)

    ax.set_xlabel("Training Step", fontsize=16)
    # ax.set_ylabel("Relative error", fontsize=16)

    if log is None:
        ax.set_ylim([0, 0.8])
    else:
        ax.set_yscale("log")
        save_path = save_path.with_name(
            f"{save_path.stem}_log{save_path.suffix}"
        )

    ax.legend(fontsize=14)
    ax.set_title(f"EMA-Smoothed Training Curve", fontsize=16)
    ax.tick_params(axis='both', labelsize=14)
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.5)

    if pos_axvline is not None:
        ax.axvline(x=pos_axvline, linestyle="--", linewidth=2)

    ax.axhline(y=0.01, linestyle="--", linewidth=1, color="black")

    fig.tight_layout()

    if save_path is not None:
        plt.savefig(save_path, dpi=300)
        print("Successfully saved plot at ", save_path)
    else:
        plt.show()

    plt.close(fig)

def plot_relative_error_p(rel_p, batch_size, log=None, pos_axvline=None, save_path=None): 
    fig, ax = plt.subplots(figsize=(8, 6))
    alpha = 0.7

    ax.plot(rel_p, label="p", color='orange', alpha=alpha)

    ax.set_xlabel("Training Step")
    ax.set_ylabel("relative error")
    if log is None:
        ax.set_ylim([0, 0.8])
    else: 
        ax.set_yscale("log")
        save_path = save_path.with_name(f"{save_path.stem}_log{save_path.suffix}") if save_path is not None else None
    ax.legend()
    ax.set_title(f"Training Curve, batch_size={batch_size}")

    if pos_axvline is not None:
        ax.axvline(x=pos_axvline, linestyle="--", linewidth=2)
    ax.axhline(y=0.01, linestyle="--", linewidth=1, color="black")
    
    fig.tight_layout()

    if save_path is not None: 
        plt.savefig(save_path, dpi=300)
        print("Successfully saved plot at ", save_path)
    else: 
        plt.show()
    
    plt.close(fig)


def plot_relative_error_p_smooth(rel_p, batch_size, log=None, pos_axvline=None, save_path=None):
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharey=True)
    alpha = 0.7

    ## Left figure: original curve
    ax = axes[0]

    ax.plot(rel_p, label="p", color="orange", alpha=alpha)

    ax.set_xlabel("Training Step", fontsize=16)
    ax.set_ylabel("Relative error", fontsize=16)

    if log is None:
        ax.set_ylim([0, 0.8])
    else:
        ax.set_yscale("log")

    ax.legend(fontsize=14)
    ax.set_title(f"Original Training Curve", fontsize=16)
    ax.tick_params(axis="both", labelsize=14)
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.5)

    if pos_axvline is not None:
        ax.axvline(x=pos_axvline, linestyle="--", linewidth=2)

    ax.axhline(y=0.01, linestyle="--", linewidth=1, color="black")

    ## Right figure: EMA-smoothed curve
    ax = axes[1]

    p_smoothed = smooth_ema(rel_p)

    ax.plot(p_smoothed, label="p", color="orange", alpha=alpha)

    ax.set_xlabel("Training Step", fontsize=16)

    if log is None:
        ax.set_ylim([0, 0.8])
    else:
        ax.set_yscale("log")
        if save_path is not None:
            save_path = save_path.with_name(
                f"{save_path.stem}_log{save_path.suffix}"
            )

    ax.legend(fontsize=14)
    ax.set_title(f"EMA-Smoothed Training Curve", fontsize=16)
    ax.tick_params(axis="both", labelsize=14)
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.5)

    if pos_axvline is not None:
        ax.axvline(x=pos_axvline, linestyle="--", linewidth=2)

    ax.axhline(y=0.01, linestyle="--", linewidth=1, color="black")

    fig.tight_layout()

    if save_path is not None:
        fig.savefig(save_path, dpi=300)
        print("Successfully saved plot at", save_path)
    else:
        plt.show()

    plt.close(fig)

def plot_training_curve(mse_test, mse_val, batch_size, log=None, pos_axvline=None, save_path=None): 
    fig, ax = plt.subplots(figsize=(8, 6))
    alpha = 0.7

    ax.plot(mse_test, label="Training Loss", color='blue', alpha=alpha)
    ax.plot(mse_val, label="Validation Loss", color='red', alpha=alpha)

    ax.set_xlabel("Training Step")
    ax.set_ylabel("Loss")
    if log is None: 
        ax.set_ylim([0, 0.2])
    else: 
        ax.set_yscale("log")
        save_path = save_path.with_name(f"{save_path.stem}_log{save_path.suffix}") if save_path is not None else None
    ax.legend()
    ax.set_title(f"Training Curve, batch_size={batch_size}")

    if pos_axvline is not None:
        ax.axvline(x=pos_axvline, linestyle="--", linewidth=2)
    ax.axhline(y=0.01, linestyle="--", linewidth=1, color="black")
    
    fig.tight_layout()

    if save_path is not None: 
        plt.savefig(save_path, dpi=300)
        print("Successfully saved plot at ", save_path)
    else: 
        plt.show()
    
    plt.close(fig)

def plot_training_curve_smooth(mse_test, mse_val, batch_size, log=None, pos_axvline=None, save_path=None): 
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharey=True)
    alpha = 0.7

    # Left: original curves
    ax = axes[0]

    ax.plot(mse_test, label="Training Loss", color='blue', alpha=alpha)
    ax.plot(mse_val, label="Validation Loss", color='red', alpha=alpha)

    ax.set_xlabel("Training Step", fontsize=16)
    ax.set_ylabel("Loss", fontsize=16)

    if log is None: 
        ax.set_ylim([0, 0.2])
    else: 
        ax.set_yscale("log")

    ax.legend(fontsize=14)
    ax.set_title(f"Original Training Curve", fontsize=16)
    ax.tick_params(axis='both', labelsize=14)
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.5)

    if pos_axvline is not None:
        ax.axvline(x=pos_axvline, linestyle="--", linewidth=2)

    ax.axhline(y=0.01, linestyle="--", linewidth=1, color="black")


    # Right: EMA-smoothed curves
    ax = axes[1]

    test_smoothed = smooth_ema(mse_test)
    val_smoothed = smooth_ema(mse_val)

    ax.plot(test_smoothed, label="Training Loss", color='blue', alpha=alpha)
    ax.plot(val_smoothed, label="Validation Loss", color='red', alpha=alpha)

    ax.set_xlabel("Training Step", fontsize=16)
    ax.set_ylabel("Loss", fontsize=16)

    if log is None: 
        ax.set_ylim([0, 0.2])
    else: 
        ax.set_yscale("log")

    ax.legend(fontsize=14)
    ax.set_title(f"EMA-Smoothed Training Curve", fontsize=16)
    ax.tick_params(axis='both', labelsize=14)
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.5)

    if pos_axvline is not None:
        ax.axvline(x=pos_axvline, linestyle="--", linewidth=2)

    ax.axhline(y=0.01, linestyle="--", linewidth=1, color="black")


    fig.tight_layout()

    if save_path is not None: 
        # Save the log version with a different filename
        if log is not None:
            save_path = save_path.with_name(
                f"{save_path.stem}_log{save_path.suffix}"
            )

        plt.savefig(save_path, dpi=300)
        print("Successfully saved plot at ", save_path)
    else: 
        plt.show()
    
    plt.close(fig)

def plot_mse(mse_test, batch_size, log=None, pos_axvline=None, save_path=None):
    fig, ax = plt.subplots(figsize=(8, 6))
    alpha = 0.7
    ax.plot(mse_test, label="Training Loss", color="blue", alpha=alpha)
    ax.set_xlabel("Training Step")
    ax.set_ylabel("Loss")
    if log is None:
        ax.set_ylim([0, 0.2])
    else:
        ax.set_yscale("log")
        save_path = save_path.with_name(f"{save_path.stem}_log{save_path.suffix}") if save_path is not None else None
    if pos_axvline is not None:
        ax.axvline(x=pos_axvline, linestyle="--", linewidth=2)
    ax.axhline(y=0.01, linestyle="--", linewidth=1, color="black")
    ax.legend()
    ax.set_title(f"Training Curve, batch_size={batch_size}")
    fig.tight_layout()
    if save_path is not None:
        plt.savefig(save_path, dpi=300)
        print("Successfully saved plot at", save_path)
    else:
        plt.show()
    plt.close(fig)

def plot_mse_smooth(mse_test, batch_size, log=None, pos_axvline=None, save_path=None):
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharey=True)
    alpha = 0.7

    # Left: original curve
    ax = axes[0]
    ax.plot(mse_test, label="Training Loss", color="blue", alpha=alpha)
    ax.set_xlabel("Training Step", fontsize=16)
    ax.set_ylabel("Loss", fontsize=16)
    if log is None:
        ax.set_ylim([0, 0.2])
    else:
        ax.set_yscale("log")
    if pos_axvline is not None:
        ax.axvline(x=pos_axvline, linestyle="--", linewidth=2)
    # ax.axhline(y=0.01, linestyle="--", linewidth=1, color="black")
    ax.legend(fontsize=14)
    ax.set_title("Original Training Curve", fontsize=16)
    ax.tick_params(axis="both", labelsize=14)
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.5)

    # Right: EMA-smoothed curve
    ax = axes[1]
    test_smoothed = smooth_ema(mse_test)
    ax.plot(test_smoothed, label="Training Loss", color="blue", alpha=alpha)
    ax.set_xlabel("Training Step", fontsize=16)
    if log is None:
        ax.set_ylim([0, 0.2])
    else:
        ax.set_yscale("log")
    if pos_axvline is not None:
        ax.axvline(x=pos_axvline, linestyle="--", linewidth=2)
    # ax.axhline(y=0.01, linestyle="--", linewidth=1, color="black")
    ax.legend(fontsize=14)
    ax.set_title("EMA-Smoothed Training Curve", fontsize=16)
    ax.tick_params(axis="both", labelsize=14)
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.5)

    fig.tight_layout()

    if save_path is not None:
        if log is not None:
            save_path = save_path.with_name(f"{save_path.stem}_log{save_path.suffix}")
        plt.savefig(save_path, dpi=300)
        print("Successfully saved plot at", save_path)
    else:
        plt.show()

    plt.close(fig)

def get_path(params, index=1, load_name=None):
    with open("config.json", "r") as f:
        configs = json.load(f)

    config = configs[str(index)]
    model_type = config["model_type"]
    pde_formulation = config["pde_formulation"]

    if load_name is None: 
        load_name = f"BonA_{params.BonA}"

    figure_folder_path = Path(f"figures/{load_name}/{model_type}/{pde_formulation}")   
    load_model_folder_path = Path(f"checkpoint/{load_name}/{model_type}/")
    save_model_folder_path = Path(f"checkpoint/{load_name}/{model_type}/{pde_formulation}")
    load_mse_folder_path = Path(f"data_mse/{load_name}/{model_type}")
    save_mse_folder_path = Path(f"data_mse/{load_name}/{model_type}/{pde_formulation}")

    folder_path = {} 
    folder_path["figure"] = figure_folder_path
    folder_path["load_model"] = load_model_folder_path
    folder_path["save_model"] = save_model_folder_path
    folder_path["load_mse"] = load_mse_folder_path
    folder_path["save_mse"] = save_mse_folder_path
    
    return config, folder_path

def create_path(path):
    path.mkdir(parents=True, exist_ok=True)

def print_memory_usage():
    process = psutil.Process(os.getpid())
    cpu_mem = process.memory_info().rss / 1024**3

    if torch.cuda.is_available():
        gpu_mem_alloc = torch.cuda.memory_allocated() / 1024**3
        gpu_mem_reserved = torch.cuda.memory_reserved() / 1024**3
        
        print(
            f"CPU Memory: {cpu_mem:.3f} GB | "
            f"GPU Allocated: {gpu_mem_alloc:.3f} GB | "
            f"GPU Reserved: {gpu_mem_reserved:.3f} GB"
        )
    else:
        print(f"CPU Memory: {cpu_mem:.3f} GB")