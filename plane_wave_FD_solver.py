import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from mpl_toolkits.mplot3d import Axes3D
from params import WaveParams1D
import torch
import torch.fft as fft
import h5py  


class FDSolver: 
    def __init__(self, params: WaveParams1D = WaveParams1D()):
        self.params = params

    def plane_wave_fd_solver(self, plot=False, save_data=True):
        Lx = 1
        dx = Lx / self.params.Nx

        # dt = 0.5 * dx / params.c0
        # Nt = int(t_end / dt)
        dt = self.params.t_end / self.params.Nt
        print(f'Nx = {self.params.Nx}, Nt = {self.params.Nt}')

        x = np.linspace(0, Lx, self.params.Nx)
        t = np.arange(self.params.Nt) * dt

        u = np.zeros(self.params.Nx)
        rho = np.zeros(self.params.Nx)
        p = np.zeros(self.params.Nx)

        p_history = np.zeros((self.params.Nt, self.params.Nx))
        u_history = np.zeros((self.params.Nt, self.params.Nx))
        rho_history = np.zeros((self.params.Nt, self.params.Nx))

        lap_frac_prev = np.zeros(self.params.Nx)

        for n in range(self.params.Nt):
            p = self.params.c0**2 * (rho + (self.params.BonA/2.0) * rho**2 / self.params.rho0)
            S_F = self.S_F(x=x, t=t[n])

            du_dt = -(1.0 / self.params.rho0) * self.ddx(p,dx) + S_F
            drho_dt = -(2.0 * rho + self.params.rho0) * self.ddx(u,dx)
            lap_frac_y  = self.fractional_laplacian_1d(rho, dx, self.params.y/2 - 1)
            lap_frac_y1 = self.fractional_laplacian_1d(rho, dx, (self.params.y+1)/2 - 1)
            
            d_lap_frac_dt = (lap_frac_y - lap_frac_prev) / dt
            L = self.params.tau * d_lap_frac_dt + self.params.eta * lap_frac_y1
            p = self.params.c0**2 * (rho + self.params.d * self.params.rho0 + (self.params.BonA/2.0) * rho**2 / self.params.rho0 - L*rho)
            u += dt * du_dt
            rho += dt * drho_dt

            u[0] = (self.params.p0 / (self.params.rho0 * self.params.c0)) * np.sin(self.params.source_freq * t[n])
            rho[0] = (self.params.p0 / self.params.c0**2) * np.sin(self.params.source_freq * t[n])

            p_history[n, :] = p
            u_history[n, :] = u
            rho_history[n, :] = rho

        if save_data:
            # Option 1: Save as HDF5 (recommended for large datasets)
            self.save_hdf5(x, t, p_history, u_history, rho_history, self.params.Nx, self.params.Nt)
            
            # # Option 2: Save as numpy files (alternative)
            # save_numpy_files(x, t, p_history, u_history, rho_history, Nx, Nt)
            
            # # Option 3: Save as CSV for selected data (small datasets only)
            # save_csv_files(x, t, p_history, u_history, rho_history)

        if plot:
            self.plot_all_variables(x, t, p_history, u_history, rho_history)
            
        return x, t, p_history, u_history, rho_history

    def ddx(self, f, dx):
            return np.gradient(f, dx)
    
    def S_F(self, x, t):
        x0 = 0.0
        sigma = self.params.c0 / (20.0 * self.params.source_freq)

        spatial = np.exp(-(x - x0)**2 / (2.0 * sigma**2))
        temporal = np.sin(2.0 * np.pi * self.params.source_freq * t)

        return self.params.p0 * spatial * temporal

    def S_M(self, x, t):
        return np.zeros_like(x)
    
    def fractional_laplacian_1d(self, f, dx, s):
        N = f.size
        k = 2.0 * np.pi * np.fft.fftfreq(N, d=dx)
        f_hat = np.fft.fft(f)
        factor = np.abs(k)**(2.0 * s)
        factor[0] = 0.0

        return np.real(np.fft.ifft(factor * f_hat))

    
    def save_hdf5(self, x, t, p_history, u_history, rho_history, Nx, Nt):
        """Save all data to HDF5 file"""
        filename = f"data/1d_FD_solution_Nx_{Nx}_Nt_{Nt}.h5"
        
        with h5py.File(filename, 'w') as f:
            f.create_dataset('x', data=x)
            f.create_dataset('t', data=t)
            f.create_dataset('p', data=p_history)
            f.create_dataset('u', data=u_history)
            f.create_dataset('rho', data=rho_history)
            
            f.attrs['Nx'] = Nx
            f.attrs['Nt'] = Nt
            f.attrs['dx'] = x[1] - x[0]
            f.attrs['dt'] = t[1] - t[0]
            
        print(f"Data saved to {filename}")

    # def save_numpy_files(x, t, p_history, u_history, rho_history, Nx, Nt):
    #     """Save data as numpy files"""
    #     np.save(f"data/x_grid_Nx_{Nx}.npy", x)
    #     np.save(f"data/t_grid_Nt_{Nt}.npy", t)
    #     np.save(f"data/pressure_Nx_{Nx}_Nt_{Nt}.npy", p_history)
    #     np.save(f"data/velocity_Nx_{Nx}_Nt_{Nt}.npy", u_history)
    #     np.save(f"data/density_Nx_{Nx}_Nt_{Nt}.npy", rho_history)
    #     print("Data saved as numpy files")

    # def save_csv_files(x, t, p_history, u_history, rho_history):
    #     """Save selected data as CSV files (careful with large datasets)"""
    #     # Save spatial profiles at last time step
    #     last_idx = -1
    #     df_last = pd.DataFrame({
    #         'x': x,
    #         'p': p_history[last_idx, :],
    #         'u': u_history[last_idx, :],
    #         'rho': rho_history[last_idx, :]
    #     })
    #     df_last.to_csv('data/last_time_step.csv', index=False)
        
    #     # Save time history at middle point
    #     mid_idx = len(x) // 2
    #     df_mid = pd.DataFrame({
    #         't': t,
    #         'p': p_history[:, mid_idx],
    #         'u': u_history[:, mid_idx],
    #         'rho': rho_history[:, mid_idx]
    #     })
    #     df_mid.to_csv('data/middle_point_history.csv', index=False)
        
    #     print("Selected data saved as CSV files")

    def plot_all_variables(self, x, t, p_history, u_history, rho_history):
        """Create plots for all variables"""
        
        # 1. 3d plots for all time and space points
        fig, axes = plt.subplots(3, 1, figsize=(5, 7))
        
        axes[0].plot(x, p_history[-1, :], 'b-', linewidth=2)
        axes[0].set_ylabel('Pressure [Pa]')
        axes[0].set_title(f'Final Time t = {t[-1]:.2e} s')
        axes[0].grid(True)
        
        axes[1].plot(x, u_history[-1, :], 'r-', linewidth=2)
        axes[1].set_ylabel('Velocity [m/s]')
        axes[1].grid(True)
        
        axes[2].plot(x, rho_history[-1, :], 'g-', linewidth=2)
        axes[2].set_xlabel('Position x [m]')
        axes[2].set_ylabel('Density [kg/m³]')
        axes[2].grid(True)
        
        plt.tight_layout()
        plt.savefig('data/all_variables_final_time.png', dpi=150)
        plt.show()
        
        # 2. heatmaps over space and time
        fig, axes = plt.subplots(3, 1, figsize=(5, 7))
        
        im0 = axes[0].imshow(p_history, extent=[x[0], x[-1], t[-1]*1e6, t[0]*1e6],
                            aspect='auto', cmap='seismic')
        axes[0].set_ylabel('Time [µs]')
        axes[0].set_title('Pressure p(x,t) [Pa]')
        plt.colorbar(im0, ax=axes[0])
        
        im1 = axes[1].imshow(u_history, extent=[x[0], x[-1], t[-1]*1e6, t[0]*1e6],
                            aspect='auto', cmap='viridis')
        axes[1].set_ylabel('Time [µs]')
        axes[1].set_title('Velocity u(x,t) [m/s]')
        plt.colorbar(im1, ax=axes[1])
        
        im2 = axes[2].imshow(rho_history, extent=[x[0], x[-1], t[-1]*1e6, t[0]*1e6],
                            aspect='auto', cmap='plasma')
        axes[2].set_xlabel('Position x [m]')
        axes[2].set_ylabel('Time [µs]')
        axes[2].set_title('Density ρ(x,t) [kg/m³]')
        plt.colorbar(im2, ax=axes[2])
        
        plt.tight_layout()
        plt.savefig('data/space_time_maps.png', dpi=150)
        plt.show()
        
        # 3. 3D plots for p, u, rho
        if len(x) * len(t) < 1000000: 
            self.plot_3d_surfaces(x, t, p_history, u_history, rho_history)

    def plot_3d_surfaces(self, x, t, p_history, u_history, rho_history):
        """Create 3D surface plots (for smaller datasets)"""
        X, T_mesh = np.meshgrid(x, t * 1e6)
        
        fig = plt.figure(figsize=(12, 5))
        
        ax1 = fig.add_subplot(131, projection='3d')
        ax1.plot_surface(X, T_mesh, p_history, cmap='seismic', linewidth=0, antialiased=True)
        ax1.set_xlabel('x [m]')
        ax1.set_ylabel('Time [µs]')
        ax1.set_zlabel('Pressure [Pa]')
        ax1.set_title('Pressure')
        
        ax2 = fig.add_subplot(132, projection='3d')
        ax2.plot_surface(X, T_mesh, u_history, cmap='viridis', linewidth=0, antialiased=True)
        ax2.set_xlabel('x [m]')
        ax2.set_ylabel('Time [µs]')
        ax2.set_zlabel('Velocity [m/s]')
        ax2.set_title('Velocity')
        
        ax3 = fig.add_subplot(133, projection='3d')
        ax3.plot_surface(X, T_mesh, rho_history, cmap='plasma', linewidth=0, antialiased=True)
        ax3.set_xlabel('x [m]')
        ax3.set_ylabel('Time [µs]')
        ax3.set_zlabel('Density [kg/m³]')
        ax3.set_title('Density')
        
        plt.tight_layout()
        plt.savefig('data/3d_surfaces.png', dpi=150)
        plt.show()

def load_solution_data(filename):
    """Load saved solution data from HDF5 file"""
    with h5py.File(filename, 'r') as f:
        x = f['x'][:]
        t = f['t'][:]
        p_history = f['p'][:]
        u_history = f['u'][:]
        rho_history = f['rho'][:]
    
    return x, t, p_history, u_history, rho_history

if __name__ == "__main__":
    FDSolver().plane_wave_fd_solver(
        plot=True,
        save_data=True
    )