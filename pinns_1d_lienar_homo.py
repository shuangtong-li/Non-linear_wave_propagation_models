import torch
import torch.nn as nn
import torch.fft as fft
import torch.autograd as autograd
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd  
from params import WaveParams1D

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
    
    def predict_fields(self, x, t):
        xt = torch.cat([x, t], dim=1)
        out = self.forward(xt)
        u   = out[:,0:1]
        rho = out[:,1:2]
        p   = out[:,2:3]
        return u, rho, p

class WavePropagationModel1D:
    def __init__(self, params: WaveParams1D = WaveParams1D()):
        self.param = params

    def residuals(self, x, u, p, rho, t):
        dudt   = autograd.grad(u, t, torch.ones_like(u),   create_graph=True)[0]
        drhodt = autograd.grad(rho, t, torch.ones_like(rho), create_graph=True)[0]

        grad_p  = autograd.grad(p, x, torch.ones_like(p),   create_graph=True)[0]
        div_u   = autograd.grad(u, x, torch.ones_like(u),   create_graph=True)[0]
        div_rho = autograd.grad(rho, x, torch.ones_like(rho), create_graph=True)[0]

        x1 = x.squeeze(-1)
        u1 = u.squeeze(-1)

        if self.param.tau != 0.0 or  self.param.eta != 0.0:
            lap_frac_y  = self._fractional_laplacian_1d(u1, x1, self.param.y/2 - 1)
            lap_frac_y1 = self._fractional_laplacian_1d(u1, x1, (self.param.y+1)/2 - 1)
            t1 = t.squeeze(-1)
            L1 = self.param.tau * autograd.grad(lap_frac_y, t1,
                                    torch.ones_like(lap_frac_y),
                                    create_graph=True)[0] + self.param.eta * lap_frac_y1
            L = L1.view(-1, 1)
        else:
            L = torch.zeros_like(u)

        SF_val = self.S_F(x,t)
        SM_val = self.S_M(x,t)

        r1 = dudt + (1.0/self.param.rho0) * grad_p - SF_val 
        r2 = drhodt + (2*rho+self.param.rho0) * div_u + u*div_rho - SM_val
        r3 = p - self.param.c0**2 * (rho + self.param.d*div_rho + (self.param.BonA/2) * (rho**2)/self.param.rho0 - L*rho)

        return r1, r2, r3

    def S_F(self, x, t):
        return 50 * torch.exp(-200 * (x-0.5)**2) * torch.exp(-(t-0.001)**2 / (2*0.0001**2)) 

    def S_M(self, x, t):
        return torch.zeros_like(x)
    
    def _fractional_laplacian_1d(self, f, x, s):
        N = x.shape[0]
        dx = (x[1] - x[0]).item()
        
        f_hat = fft.fft(f)
        k = 2 * torch.pi * torch.fft.fftfreq(N, dx)
        factor = torch.abs(k)**(2*s)
        f_hat_frac = factor * f_hat
        
        f_frac = torch.real(fft.ifft(f_hat_frac))
        
        return f_frac
    
if __name__ == "__main__":
    torch.manual_seed(123)

Nt, T = 300, 1
pinn = FCN(2,3,64,3)
simulation = WavePropagationModel1D()

try:
    exact_data = pd.read_excel(f"data/1d_exact_Nt_{Nt}.xlsx")
    p_exact_np = exact_data.values.flatten().reshape(-1, 1)
    t_exact_np = np.linspace(0, T, Nt).reshape(-1, 1)
except:
    print("Warning: Could not load exact solution. Creating dummy data.")
    t_exact_np = np.linspace(0, T, Nt).reshape(-1, 1)
    p_exact_np = np.sin(2 * np.pi * t_exact_np) 

t_test = torch.tensor(t_exact_np, dtype=torch.float32)

x_test = 0.5 * torch.ones_like(t_test)
xt_test = torch.cat([x_test, t_test], dim=1)

optimiser = torch.optim.Adam(pinn.parameters(),lr=1e-3)

# steps = 15001
# interval = 5000
steps = 1001
interval = 500
for i in range(steps):
    optimiser.zero_grad()

    lambda1, lambda2 = 1e-1, 1e-4

    # compute MSE_PDE
    x_physics = torch.rand(500, 1, requires_grad=True)
    t_physics = torch.rand(500, T, requires_grad=True)
    xt_physics = torch.cat([x_physics, t_physics], dim=1)

    pred_physics = pinn(xt_physics)
    u_physics   = pred_physics[:,0:1]
    rho_physics = pred_physics[:,1:2]
    p_physics   = pred_physics[:,2:3]

    # Residuals for physics points
    r1_ph, r2_ph, r3_ph = simulation.residuals(x_physics, u_physics, p_physics, rho_physics, t_physics)
    MSE_PDE = (r1_ph**2 + r2_ph**2 + r3_ph**2).mean()          

    # compute MSE_PDE at source points
    x_src = 0.5 * torch.ones(100, 1, requires_grad=True) 
    t_src = torch.rand(100,1, requires_grad=True)
    xt_src = torch.cat([x_src, t_src], dim=1)

    pred_src = pinn(xt_src)
    u_src   = pred_src[:,0:1]
    rho_src = pred_src[:,1:2]
    p_src   = pred_src[:,2:3]

    r1_src, r2_src, r3_src = simulation.residuals(x_src, u_src, p_src, rho_src, t_src)
    MSE_PDE_src = (r1_src**2 + r2_src**2 + r3_src**2).mean()  

    # compute MSE_S
    # Source region should focus around x=0.5
    # x_s = 0.5 + 0.1 * (torch.rand(500, 1, requires_grad=True) - 0.5)  # Random around x=0.5
    # t_s = torch.rand(500,1, requires_grad=True)
    # xt_s = torch.cat([x_s, t_s], dim=1)
    # pred_s = pinn(xt_s)
    # u_s   = pred_s[:,0:1]
    # rho_s = pred_s[:,1:2]
    # p_s   = pred_s[:,2:3]

    # r1_s, r2_s, r3_s = simulation.residuals(x_s, u_s, p_s, rho_s, t_s)
    # MSE_S = (r1_s**2 + r2_s**2 + r3_s**2).mean()
    MSE_S = 0

    # Add initial/boundary condition loss if needed
    # Example: MSE_IC for initial conditions
    
    # backpropagate joint loss, take optimiser step
    loss = lambda1*(MSE_PDE+MSE_PDE_src) + lambda2*MSE_S
    loss.backward()
    optimiser.step()

    # plot the result as training progresses
    if i % interval == 0:
        print(f"Step {i}, Loss: {loss.item():.6f}")
        with torch.no_grad():
            p_pred = pinn(xt_test)[:, 2:3]  # Get pressure predictions
            
        plt.figure(figsize=(8,4))
        
        # Plot training points
        # plt.subplot(1, 2, 1)
        # plt.scatter(t_physics.detach()[:,0],
        #             torch.zeros_like(t_physics)[:,0], s=20, lw=0, color="green", alpha=0.6, label="Physics points")
        # plt.scatter(t_s.detach()[:,0],
        #             torch.zeros_like(t_s)[:,0], s=20, lw=0, color="red", alpha=0.6, label="Source points")
        # plt.xlabel("Time")
        # plt.ylabel("Position (dummy)")
        # plt.legend()
        # plt.title(f"Training points - Step {i}")
        
        # Plot solution
        plt.subplot(1, 2, 2)
        plt.plot(t_test[:,0], p_exact_np[:,0], label="Exact solution", color="grey", linewidth=0.5)
        plt.plot(t_test[:,0], p_pred[:,0], label="PINN solution", color="green")
        plt.xlabel("Time")
        plt.ylabel("Pressure")
        plt.legend()
        plt.title(f"Pressure at x=0.5 - Step {i}")
        
        plt.tight_layout()
        plt.show()