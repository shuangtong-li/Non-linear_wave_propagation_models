import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd  
import h5py
from params import kWave1D

class FCN(nn.Module):
    def __init__(self, N_INPUT=2, N_OUTPUT=3, N_HIDDEN=64, N_LAYERS=6):
        super().__init__()
        activation = nn.Tanh
        self.fcs = nn.Sequential(*[
                        nn.Linear(N_INPUT, N_HIDDEN),
                        activation()])
        self.fch = nn.Sequential(*[
                        nn.Sequential(*[
                            nn.Linear(N_HIDDEN, N_HIDDEN),
                            activation()]) for _ in range(N_LAYERS-1)])
        self.fce = nn.Linear(N_HIDDEN, N_OUTPUT)

    def forward(self, x):
        x = self.fcs(x)
        x = self.fch(x)
        x = self.fce(x)
        return x
    
    # def predict_fields(self, x_hat, t_hat):
    #     xt = torch.cat([x_hat, t_hat], dim=1)
    #     out = self.forward(xt)
    #     u_hat = out[:,0:1]
    #     rho_hat = out[:,1:2]
    #     p_hat = out[:,2:3]
    #     return u_hat, rho_hat, p_hat

class WavePropagationModel1D:
    def __init__(self, params: kWave1D = kWave1D()):
        self.params = params

        # normalisation
        self.x_scale = 1e-3
        self.t_scale = 1e-5
        self.p_scale = 1e7
        self.rho_scale = 1e3
        self.u_scale = 1

        self.x0 = (self.params.source_pos-1) * self.params.dx  # source point

    # def residuals(self, x, t, u, p, rho):
    #     '''calculte the reisudals of the PDE system:
    #         r1 = du/dt + (1/rho0) * div_p - S_F
    #         r2 = drho/dt + (2*rho + rho0) * div_u + u * div_rho - S_M
    #         r3 = p - c0^2 * (rho + d * div_rho + (BonA/2)*(rho^2)/rho0 - L*rho)
    #         L = tau * d/dt(-Delta)^(y/2-1) + eta * (-Delta)^((y+1)/2 - 1)
    #     '''

    #     dudt   = torch.autograd.grad(u, t, torch.ones_like(u), create_graph=True)[0]
    #     drhodt = torch.autograd.grad(rho, t, torch.ones_like(rho), create_graph=True)[0]

    #     div_p  = torch.autograd.grad(p, x, torch.ones_like(p), create_graph=True)[0]
    #     div_u   = torch.autograd.grad(u, x, torch.ones_like(u), create_graph=True)[0]
    #     div_rho = torch.autograd.grad(rho, x, torch.ones_like(rho), create_graph=True)[0]

    #     x1 = x.squeeze(-1)
    #     u1 = u.squeeze(-1)

    #     if self.params.tau != 0.0 or self.params.eta != 0.0:
    #         lap_frac_y1  = self._fractional_laplacian_1d(u1, x1, self.params.y/2 - 1)
    #         lap_frac_y2 = self._fractional_laplacian_1d(u1, x1, (self.params.y+1)/2 - 1)
    #         t1 = t.squeeze(-1)
    #         L1 = (self.params.tau * torch.autograd.grad(lap_frac_y1, t1, torch.ones_like(lap_frac_y1), create_graph=True)[0] 
    #               + self.params.eta * lap_frac_y2) # need to be fix
    #         L = L1.view(-1, 1)
    #     else:
    #         L = torch.zeros_like(u)

    #     SF_val = self.S_F(x, t)
    #     SM_val = self.S_M(x, t)

    #     r1 = dudt + (1.0/self.params.rho0) * div_p - SF_val 
    #     r2 = drhodt + (2*rho+self.params.rho0) * div_u + u*div_rho - SM_val
    #     r3 = p - self.params.c0**2 * (rho + self.params.d*div_rho + (self.params.BonA/2) * (rho**2)/self.params.rho0 - L*rho)

    #     return r1, r2, r3

    def residuals(self, x_hat, t_hat, u_hat, p_hat, rho_hat):

        # rescale fields only (NOT x,t)
        u   = u_hat   * self.u_scale
        p   = p_hat   * self.p_scale
        rho = rho_hat * self.rho_scale

        # gradients w.r.t. scaled variables
        du_dthat = torch.autograd.grad(
            u_hat, t_hat, torch.ones_like(u_hat), create_graph=True
        )[0]

        drho_dthat = torch.autograd.grad(
            rho_hat, t_hat, torch.ones_like(rho_hat), create_graph=True
        )[0]

        dp_dxhat = torch.autograd.grad(
            p_hat, x_hat, torch.ones_like(p_hat), create_graph=True
        )[0]

        du_dxhat = torch.autograd.grad(
            u_hat, x_hat, torch.ones_like(u_hat), create_graph=True
        )[0]

        drho_dxhat = torch.autograd.grad(
            rho_hat, x_hat, torch.ones_like(rho_hat), create_graph=True
        )[0]

        # chain rule
        dudt   = self.u_scale   / self.t_scale * du_dthat
        drhodt = self.rho_scale / self.t_scale * drho_dthat

        div_p   = self.p_scale   / self.x_scale * dp_dxhat
        div_u   = self.u_scale   / self.x_scale * du_dxhat
        div_rho = self.rho_scale / self.x_scale * drho_dxhat

        # source term (use physical t)
        t = t_hat * self.t_scale
        x = x_hat * self.x_scale

        SF_val = self.S_F(x, t)
        SM_val = self.S_M(x, t)

        r1 = dudt + (1.0 / self.params.rho0) * div_p - SF_val
        r2 = drhodt + (2*rho + self.params.rho0) * div_u + u * div_rho - SM_val
        r3 = p - self.params.c0**2 * (
            rho
            + self.params.d * div_rho
            + (self.params.BonA / 2) * rho**2 / self.params.rho0
        )

        return r1, r2, r3

    def scale_xt(self, x, t):
        '''# scale x, t to x_hat, t_hat'''
        x_hat = x * self.x_scale
        t_hat = t * self.t_scale
        return x_hat, t_hat

    def rescale_xt(self, x_hat, t_hat):
        '''# rescale x_hat, t_hat to x, t'''
        x = x_hat / self.x_scale
        t = t_hat / self.t_scale
        return x, t
    
    def scale_u_p_rho(self, u, p, rho):
        '''scale x, t, u, p, rho to u_hat, p_hat, rho_hat'''
        u_hat = u / self.u_scale
        p_hat = p / self.p_scale
        rho_hat = rho / self.rho_scale
        return u_hat, p_hat, rho_hat
    
    def rescale_u_p_rho(self, u_hat, p_hat, rho_hat):
        '''rescale u_hat, p_hat, rho_hat to u, p, rho'''
        u = u_hat * self.u_scale
        p = p_hat * self.p_scale
        rho = rho_hat * self.rho_scale
        return u, p, rho
        
    def scale(self, x, t, u, p, rho):
        '''scale x, t, u, p, rho to x_hat, t_hat, u_hat, p_hat, rho_hat'''
        x_hat = x / self.x_scale
        t_hat = t / self.t_scale
        u_hat = u / self.u_scale
        p_hat = p / self.p_scale
        rho_hat = rho / self.rho_scale
        return x_hat, t_hat, u_hat, p_hat, rho_hat
    
    def rescale(self, x_hat, t_hat, u_hat, p_hat, rho_hat):
        '''rescale x_hat, t_hat, u_hat, p_hat, rho_hat to x, t, u, p, rho'''
        x = x_hat * self.x_scale
        t = t_hat * self.t_scale
        u = u_hat * self.u_scale
        p = p_hat * self.p_scale
        rho = rho_hat * self.rho_scale
        return x, t, u, p, rho

    def S_F(self, x, t):
        mask = (x == self.x0)         
        mask = mask.float()       
        return mask * self.params.p0 * torch.sin(2.0 * torch.pi * self.params.source_freq * t)

    def S_M(self, x, t):
        return torch.zeros_like(x)
    
    def _fractional_laplacian_1d(self, f, x, s):
        N = x.shape[0]
        dx = (x[1] - x[0]).item()
        
        f_hat = torch.fft.fft(f)
        k = 2 * torch.pi * torch.fft.fftfreq(N, dx)
        factor = torch.abs(k)**(2*s)
        f_hat_frac = factor * f_hat
        
        f_frac = torch.real(torch.fft.ifft(f_hat_frac))
        
        return f_frac
    
def simulate_1d_wave_propagation(N_sample_pde=500, N_sample_src=500, N_sample_s=500, test=True, t_trial=None, x_trial=None):
    '''
    t_trial: the time step at which to plot the solution. 
    x_trial: the spatial location at which to plot the solution. 
    '''
    torch.manual_seed(123)

    params = kWave1D()
    pinn = FCN(2,3,64,3)
    simulation = WavePropagationModel1D(params)

    if t_trial == None and x_trial == None: # if both are none, plot the solution at final time
        t_trial = params.t_end
    elif t_trial != None and x_trial != None: # if both are specified, raise error and plot the solution at the specified time
        print("please specify either t_trial or x_trial, not both.")

    try:
        exact_data = pd.read_excel(f"data/1d_exact_Nt_{params.Nt}_Nx_{params.Nx}.xlsx")
        p_exact_np = exact_data.values.flatten().reshape(-1, 1)
        t_exact_np = np.linspace(0, params.t_end, params.Nt).reshape(-1, 1)
    except:
        print("Warning: Could not load exact solution.") 

    t_test = torch.tensor(t_exact_np, dtype=torch.float32)
    x_test = 0.5 * torch.ones_like(t_test)
    xt_test = torch.cat([x_test, t_test], dim=1)

    optimiser = torch.optim.Adam(pinn.parameters(),lr=1e-3)

    if test:
        steps = 1001
        interval = 500
    else:
        steps = 15001
        interval = 5000
    
    # training
    for i in range(steps):
        optimiser.zero_grad()

        lambda_PDE = 1

        # compute MSE_PDE
        ix = torch.randint(0, params.Nx, (N_sample_pde,))
        it = torch.randint(0, params.Nt, (N_sample_pde,))
        x_physics = ix.float().unsqueeze(1) * params.dx
        t_physics = it.float().unsqueeze(1) * params.dt
        x_physics.requires_grad_(True)
        t_physics.requires_grad_(True)

        x_physics_hat, t_physics_hat = simulation.scale_xt(x_physics, t_physics)
        xt_physics_hat = torch.cat([x_physics_hat, t_physics_hat], dim=1)

        pred_physics = pinn(xt_physics_hat)
        u_physics_hat = pred_physics[:,0:1]
        rho_physics_hat = pred_physics[:,1:2]
        p_physics_hat = pred_physics[:,2:3]
        
        # x_physics, t_physics, u_physics, p_physics, rho_physics = simulation.rescale(x_physics_hat, t_physics_hat, u_physics_hat, p_physics_hat, rho_physics_hat)
    
        r1_ph, r2_ph, r3_ph = simulation.residuals(x_physics_hat, t_physics_hat, u_physics_hat, p_physics_hat, rho_physics_hat)
        MSE_PDE = (r1_ph**2 + r2_ph**2 + r3_ph**2).mean()     

        # compute MSE_PDE at source points
        x_src = torch.full((N_sample_src, 1), simulation.x0, requires_grad=True)
        t_src = torch.rand(N_sample_src, 1, requires_grad=True)* i/steps * params.t_end
        
        x_src_hat, t_src_hat = simulation.scale_xt(x_src, t_src)
        xt_src_hat = torch.cat([x_src_hat, t_src_hat], dim=1)

        pred_src = pinn(xt_src_hat)
        u_src_hat = pred_src[:,0:1]
        rho_src_hat = pred_src[:,1:2]
        p_src_hat = pred_src[:,2:3]

        # u_src, p_src, rho_src = simulation.rescale_u_p_rho(u_src_hat, p_src_hat, rho_src_hat)

        r1_src, r2_src, r3_src = simulation.residuals(x_src_hat, t_src_hat, u_src_hat, p_src_hat, rho_src_hat)
        MSE_PDE_src = (r1_src**2 + r2_src**2 + r3_src**2).mean()

        # compute MSE_S

        # x_fd, t_fd, p_fd, u_fd, rho_fd = load_solution_data(f"data/1d_FD_solution_Nx_{params.Nx}_Nt_{params.Nt}.h5")
        with h5py.File(f'data/1d_kWave_Nt_{params.Nt}_Nx_{params.Nx}.mat', 'r') as f:
            p_fd = np.array(f['sensor_data']['p'])
            u_fd = np.array(f['sensor_data']['ux'])
            rho_fd = np.array(f['sensor_data']['rho'])
            p_fd = p_fd.T  
            u_fd = u_fd.T
            rho_fd = rho_fd.T 
        
        assert p_fd.shape == (params.Nx, params.Nt), f"Unexpected p_fd shape: {p_fd.shape}"
        assert u_fd.shape == (params.Nx, params.Nt), f"Unexpected u_fd shape: {u_fd.shape}"
        assert rho_fd.shape == (params.Nx, params.Nt), f"Unexpected rho_fd shape: {rho_fd.shape}"

        x_fd = np.linspace(0, params.dx*(params.Nx-1), params.Nx)
        t_fd = np.linspace(0, params.dt*(params.Nt-1), params.Nt)

        ix = torch.randint(0, params.Nx, (N_sample_s,))
        it = torch.randint(0, params.Nt, (N_sample_s,))

        x_d = torch.tensor(x_fd[ix], dtype=torch.float32).unsqueeze(1)
        t_d = torch.tensor(t_fd[it], dtype=torch.float32).unsqueeze(1)
        u_d = torch.tensor(u_fd[ix, it], dtype=torch.float32).unsqueeze(1)
        p_d = torch.tensor(p_fd[ix, it], dtype=torch.float32).unsqueeze(1)
        rho_d = torch.tensor(rho_fd[ix, it], dtype=torch.float32).unsqueeze(1)

        x_d_hat, t_d_hat = simulation.scale_xt(x_d, t_d)
        xt_d_hat = torch.cat([x_d_hat, t_d_hat], dim=1)

        pred_d = pinn(xt_d_hat)
        u_pred_hat = pred_d[:,0:1]
        rho_pred_hat = pred_d[:,1:2]
        p_pred_hat = pred_d[:,2:3]

        u_pred, p_pred, rho_pred = simulation.rescale_u_p_rho(u_pred_hat, p_pred_hat, rho_pred_hat)
        MSE_S = ((u_pred-u_d)**2 + (p_pred-p_d)**2 + (rho_pred-rho_d)**2).mean()
        
        # loss = lambda1*(MSE_PDE + MSE_PDE_src) + lambda2*MSE_S
        loss = lambda_PDE * (MSE_PDE + MSE_PDE_src) + MSE_S
        loss.backward()
        optimiser.step()

        # plot the result as training progresses
        if i % interval == 0:
            print(f"Step {i}, Loss: {loss.item():.6f}")
            
            if t_trial != None:
                x_plot = torch.tensor(x_fd, dtype=torch.float32).unsqueeze(1)
                t_plot = torch.full_like(x_plot, float(t_trial))

                x_plot_hat, t_plot_hat = simulation.scale_xt(x_plot, t_plot)
                xt_plot_hat = torch.cat([x_plot_hat, t_plot_hat], dim=1)

                with torch.no_grad():
                    pred_plot_hat = pinn(xt_plot_hat)
                    p_pred_x_hat = pred_plot_hat[:, 2].cpu().numpy()
                    p_pred_x = p_pred_x_hat * simulation.p_scale

                plt.figure(figsize=(8,4))

                # plotting FD solution vs PINN solution at t = t_trial
                plt.subplot(1, 2, 1)
                plt.plot(x_fd, p_fd[-1,:], label="K-Wave solution", color="grey", linewidth=0.8)
                plt.plot(x_fd, p_pred_x, label="PINN solution", color="green", linewidth=0.8)
                plt.xlabel("x")
                plt.ylabel("Pressure")
                plt.legend()
                plt.title(f"FD vs PINN at Step {i}, t={t_trial:.2e} s")

                # plotting analytical solution vs PINN solution at t = t_trial
                plt.subplot(1, 2, 2)
                # plt.plot(x_fd, p_exact_np[:,0], label="Analytical solution", color="grey", linewidth=0.8)
                # plt.plot(x_fd, p_pred_x, label="PINN solution", color="green", linewidth=0.8)
                plt.xlabel("x")
                plt.ylabel("Pressure")
                plt.legend()
                plt.title(f"Analytical vs PINN at Step {i}, t={t_trial:.2e} s")

                plt.tight_layout()
                plt.show()

            else:
                t_plot = torch.tensor(t_fd, dtype=torch.float32).unsqueeze(1)
                x_plot = torch.full_like(t_plot, float(x_trial))

                x_plot_hat, t_plot_hat = simulation.scale_xt(x_plot, t_plot)
                xt_plot_hat = torch.cat([x_plot_hat, t_plot_hat], dim=1)

                with torch.no_grad():
                    pred_plot_hat = pinn(xt_plot_hat)
                    p_pred_t_hat = pred_plot_hat[:, 2].cpu().numpy()
                    p_pred_t = p_pred_t_hat * simulation.p_scale

                ix = int(x_trial * (params.Nx - 1))
                p_fd_line = p_fd[ix, :] 

                plt.figure(figsize=(8,4))

                # plotting FD solution vs PINN solution at x = x_trial
                plt.subplot(1, 2, 1)

                # plt.plot(t_fd, p_fd_line, label="K-Wave solution", color="grey", linewidth=0.8)
                plt.plot(t_fd, p_pred_t, label="PINN solution", color="green", linewidth=0.8)
                plt.xlabel("t")
                plt.ylabel("Pressure")
                plt.legend()
                plt.title(f"FD vs PINN at Step {i}, x={x_trial:.2f} m")

                # plotting analytical solution vs PINN solution at x = x_trial
                plt.subplot(1, 2, 2)
                # plt.plot(t_fd, p_exact_np[:,0], label="Analytical solution", color="grey", linewidth=0.8)
                # plt.plot(t_fd, p_pred_t, label="PINN solution", color="green", linewidth=0.8)
                plt.xlabel("t")
                plt.ylabel("Pressure")
                plt.legend()
                plt.title(f"Analytical vs PINN at Step {i}, x={x_trial:.2f} m")

                plt.tight_layout()
                plt.show()

if __name__ == "__main__":
    simulate_1d_wave_propagation(test=False, x_trial=0)