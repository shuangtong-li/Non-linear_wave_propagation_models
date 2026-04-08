import torch
import torch.nn as nn
import numpy as np
import math

class FourierFeatures(nn.Module):
    def __init__(self, in_dim, n_freq=64, scale=10.0):
        super().__init__()
        B = torch.randn(in_dim, n_freq) * scale
        self.register_buffer("B", B)

    def forward(self, x):
        proj = 2 * np.pi * x @ self.B
        return torch.cat([torch.sin(proj), torch.cos(proj)], dim=-1)

class FourierPINN(nn.Module):
    def __init__(self, in_dim=2, n_freq=64, hidden=128, layers=4, scale=10.0):
        super().__init__()

        self.ff = FourierFeatures(in_dim, n_freq, scale=scale)
        ff_dim = 2 * n_freq

        # trunk for u
        trunk_u = [nn.Linear(ff_dim, hidden), nn.Softplus()]
        for _ in range(layers - 1):
            trunk_u += [nn.Linear(hidden, hidden), nn.Softplus()]
        self.trunk_u = nn.Sequential(*trunk_u)
        self.head_u = nn.Linear(hidden, 1)

        # trunk for rho
        trunk_rho = [nn.Linear(ff_dim, hidden), nn.Softplus()]
        for _ in range(layers - 1):
            trunk_rho += [nn.Linear(hidden, hidden), nn.Softplus()]
        self.trunk_rho = nn.Sequential(*trunk_rho)
        self.head_rho = nn.Linear(hidden, 1)

        # trunk for p
        trunk_p = [nn.Linear(ff_dim, hidden), nn.Softplus()]
        for _ in range(layers - 1):
            trunk_p += [nn.Linear(hidden, hidden), nn.Softplus()]
        self.trunk_p = nn.Sequential(*trunk_p)
        self.head_p = nn.Linear(hidden, 1)

    def forward(self, x):
        x = self.ff(x)

        hu = self.trunk_u(x)
        hrho = self.trunk_rho(x)
        hp = self.trunk_p(x)

        u = self.head_u(hu)
        rho = self.head_rho(hrho)
        p = self.head_p(hp)

        return torch.cat([u, rho, p], dim=1)

class StandardPINN(nn.Module):
    def __init__(self, in_dim=2, hidden=64, layers=4):
        super().__init__()

        def build_trunk():
            net = [nn.Linear(in_dim, hidden), nn.Softplus()]
            for _ in range(layers - 1):
                net += [nn.Linear(hidden, hidden), nn.Softplus()]
            return nn.Sequential(*net)

        # trunk for u
        self.trunk_u = build_trunk()
        self.head_u = nn.Linear(hidden, 1)

        # trunk for rho
        self.trunk_rho = build_trunk()
        self.head_rho = nn.Linear(hidden, 1)

        # trunk for p
        self.trunk_p = build_trunk()
        self.head_p = nn.Linear(hidden, 1)

    def forward(self, x):
        
        hu = self.trunk_u(x)
        hrho = self.trunk_rho(x)
        hp = self.trunk_p(x)

        u = self.head_u(hu)
        rho = self.head_rho(hrho)
        p = self.head_p(hp)

        return torch.cat([u, rho, p], dim=1)

'''The following SIREN network is based on Sitzmann et al.'s paper and their code. '''
class SineLayer(nn.Module):
    def __init__(self, in_dim, out_dim, is_first=False, omega_0=30):
        super().__init__()
        self.omega_0 = omega_0
        self.is_first = is_first
        self.linear = nn.Linear(in_dim, out_dim)
        self.init_weights()

    def init_weights(self):
        with torch.no_grad():
            if self.is_first:
                self.linear.weight.uniform_(-1 / self.linear.in_features,
                                             1 / self.linear.in_features)
            else:
                bound = math.sqrt(6 / self.linear.in_features) / self.omega_0
                self.linear.weight.uniform_(-bound, bound)

    def forward(self, x):
        return torch.sin(self.omega_0 * self.linear(x))

class SIRENPINN(nn.Module):
    def __init__(self, in_dim=2, hidden=128, layers=4):
        super().__init__()

        first_omega_0 = 30
        hidden_omega_0 = 10

        def build_trunk():
            net = [SineLayer(in_dim, hidden, is_first=True, omega_0=first_omega_0)]
            for _ in range(layers - 1):
                net.append(SineLayer(hidden, hidden, omega_0=hidden_omega_0))
            return nn.Sequential(*net)

        self.trunk_u = build_trunk()
        self.trunk_rho = build_trunk()
        self.trunk_p = build_trunk()

        self.head_u = nn.Linear(hidden, 1)
        self.head_rho = nn.Linear(hidden, 1)
        self.head_p = nn.Linear(hidden, 1)

        self.init_heads()

    def init_heads(self):
        with torch.no_grad():
            for head in [self.head_u, self.head_rho, self.head_p]:
                bound = math.sqrt(6 / head.in_features) / 30
                head.weight.uniform_(-bound, bound)

    def forward(self, x):
        hu = self.trunk_u(x)
        hrho = self.trunk_rho(x)
        hp = self.trunk_p(x)

        u = self.head_u(hu)
        rho = self.head_rho(hrho)
        p = self.head_p(hp)

        return torch.cat([u, rho, p], dim=1)

# def simulate_1d_linear_wave_propagation(params: LinearHomo1D = LinearHomo1D(), N_sample_pde=500, N_sample_src=500, N_sample_s=500, test=False, lambda_PDE=1, save_plot=False):
#     '''
#     N_sample_pde: (int) the number of sampled points for computing MSE_PDE. 
#     N_sample_src: (int) the number of sampled points for computing MSE_PDE_src.
#     N_sample_s: (int) the number of sampled points for computing MSE_S (supervised learning).
#     test: (bool) whether to run a quick test or the full training.
#     t_trial: (float) the time step at which to plot the solution. 
#     x_trial: (float) the spatial location at which to plot the solution. 
#     lambda_PDE: (float) the hyperparameter for balancing two terms in the loss function.
#     save_plot: (bool) whether to save plots or not.
#     '''
#     device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#     print("Using device:", device)
#     if torch.cuda.is_available():
#         print("GPU:", torch.cuda.get_device_name(0))

#     torch.manual_seed(123)
#     np.random.seed(123)

#     pinn = MultiOutputFFN(in_dim=2, n_freq=64, hidden=128, layers=4).to(device)
#     simulation = WavePropagationModel1D(params)
    
#     optimiser = torch.optim.Adam(pinn.parameters(), lr=1e-3)

#     steps = 1501 if test else 30001
#     interval = 500 if test else 10000
    
#     '''
#     start training
#     '''
#     if torch.cuda.is_available():
#         torch.cuda.synchronize()

#     plot_time = 0.0
#     start_time = time.time()

#     '''first part of training (only MSE_S)'''
#     for i in range(int(0.5*(steps-1))):
#         optimiser.zero_grad()

#         # compute MSE_S
#         X, Y = simulation.sample_batch(N_sample_s, device)
#         pred = pinn(X)

#         loss_u = nn.MSELoss()(pred[:, 0], Y[:, 0])
#         loss_rho = nn.MSELoss()(pred[:, 1], Y[:, 1])
#         loss_p = nn.MSELoss()(pred[:, 2], Y[:, 2])

#         loss = loss_u + loss_rho + loss_p
#         loss.backward()
#         optimiser.step()

#         '''plot the result as training progresses'''
#         if i % interval == 0:
#             if torch.cuda.is_available():
#                 torch.cuda.synchronize()

#             end_time = time.time()- plot_time

#             print(
#                 f"Step {i:5d} | "
#                 f"Accumulated time used {end_time - start_time:.2f} seconds \n"
#                 f"Total Loss {loss.item():.4e} | "
#                 f"Loss on u {loss_u.item():.4e} | "
#                 f"Loss on rho {loss_rho.item():.4e} | "
#                 f"Loss on p {loss_p.item():.4e} "            
#                 ) 
            
#             plot_start_time = time.time()
#             simulation.plot_model_result(step=i, pinn=pinn, save=save_plot)
#             plot_time = time.time() - plot_start_time

#     # optimiser = torch.optim.Adam(pinn.parameters(), lr=1e-4) # reset the learning rate

#     '''second part of training (MSE_S + MSE_PDE)'''
#     for i in range(int(0.5*(steps-1)), steps):
#         optimiser.zero_grad()

#         # compute MSE_PDE
#         ix = torch.randint(0, params.Nx, (N_sample_pde,), device=device)
#         it = torch.randint(0, params.Nt, (N_sample_pde,), device=device)
#         x_physics = ix.float().unsqueeze(1) * params.dx
#         t_physics = it.float().unsqueeze(1) * params.dt
#         x_physics.requires_grad_(True)
#         t_physics.requires_grad_(True)

#         x_physics_hat, t_physics_hat, _, _, _ = simulation.scale(x=x_physics, t=t_physics)
#         xt_physics_hat = torch.cat([x_physics_hat, t_physics_hat], dim=1)

#         pred_physics = pinn(xt_physics_hat)
#         u_physics_hat = pred_physics[:,0:1]
#         rho_physics_hat = pred_physics[:,1:2]
#         p_physics_hat = pred_physics[:,2:3]
            
#         r1_ph, r2_ph, r3_ph = simulation.residuals_scaled(x_physics_hat, t_physics_hat, u_physics_hat, p_physics_hat, rho_physics_hat)
#         MSE_PDE = (r1_ph**2 + r2_ph**2 + r3_ph**2).mean()     

#         '''compute MSE_PDE at the source point'''
#         x_src = torch.full((N_sample_src, 1), params.x0, device=device, requires_grad=True)
#         t_src = torch.rand(N_sample_src, 1, device=device, requires_grad=True)* i/steps * params.t_end
        
#         x_src_hat, t_src_hat, _, _, _ = simulation.scale(x=x_src, t=t_src)
#         xt_src_hat = torch.cat([x_src_hat, t_src_hat], dim=1)

#         pred_src = pinn(xt_src_hat)
#         u_src_hat = pred_src[:,0:1]
#         rho_src_hat = pred_src[:,1:2]
#         p_src_hat = pred_src[:,2:3]

#         r1_src, r2_src, r3_src = simulation.residuals_scaled(x_src_hat, t_src_hat, u_src_hat, p_src_hat, rho_src_hat)
#         MSE_PDE_src = (r1_src**2 + r2_src**2 + r3_src**2).mean()

#         '''compute MSE_S'''
#         X, Y = simulation.sample_batch(N_sample_s, device)
#         pred = pinn(X)

#         loss_u = nn.MSELoss()(pred[:, 0], Y[:, 0])
#         loss_rho = nn.MSELoss()(pred[:, 1], Y[:, 1])
#         loss_p = nn.MSELoss()(pred[:, 2], Y[:, 2])

#         MSE_S = loss_u + loss_rho + loss_p
        
#         loss = lambda_PDE * (MSE_PDE + MSE_PDE_src) + MSE_S
#         loss.backward()
#         optimiser.step()

#         '''plot the result as training progresses'''
#         if i % interval == 0:
#             if torch.cuda.is_available():
#                 torch.cuda.synchronize()

#             end_time = time.time() - plot_time

#             print(
#                 f"Step {i:5d} | "
#                 f"Accumulated time used {end_time - start_time:.2f} seconds \n"
#                 f"Total Loss {loss.item():.4e} | \n"
#                 f"Loss on u {loss_u.item():.4e} | "
#                 f"Loss on rho {loss_rho.item():.4e} | "
#                 f"Loss on p {loss_p.item():.4e} | \n"
#                 f"Loss on PDE {MSE_PDE.item():.4e} | "
#                 f'r1 {r1_ph.mean().item():.4e}, r2 {r2_ph.mean().item():.4e}, r3 {r3_ph.mean().item():.4e} \n'
#                 f"Loss on PDE_src {MSE_PDE_src.item():.4e} \n"
#                 f'r1_src {r1_src.mean().item():.4e}, r2_src {r2_src.mean().item():.4e}, r3_src {r3_src.mean().item():.4e}'
#             )

#             plot_start_time = time.time()
#             simulation.plot_model_result(step=i, pinn=pinn, save=save_plot)
#             plot_time = time.time() - plot_start_time

# if __name__ == "__main__":
#     simulate_1d_linear_wave_propagation(N_sample_s=2048, test=True, lambda_PDE=1e-16)