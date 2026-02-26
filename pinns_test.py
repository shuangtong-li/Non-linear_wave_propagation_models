import torch
import torch.nn as nn
import numpy as np
import h5py
import time

from params import LinearHomo1D
from plot_setting import plot_options
from utils import plot_2d_fixed_t, plot_2d_fixed_x, plot_3d

class FourierFeatures(nn.Module):
    def __init__(self, in_dim, n_freq=64, scale=10.0):
        super().__init__()
        B = torch.randn(in_dim, n_freq) * scale
        self.register_buffer("B", B)

    def forward(self, x):
        proj = 2 * np.pi * x @ self.B
        return torch.cat([torch.sin(proj), torch.cos(proj)], dim=-1)

class MultiOutputFFN(nn.Module):
    def __init__(self, in_dim=2, n_freq=64, hidden=128, layers=4):
        super().__init__()

        self.ff = FourierFeatures(in_dim, n_freq)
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
    
class WavePropagationModel1D:
    def __init__(self, params: LinearHomo1D = LinearHomo1D()):
        self.params = params
        self.x_fd = np.linspace(0, params.dx*(params.Nx - 1), params.Nx)
        self.t_fd = np.linspace(0, params.dt*(params.Nt - 1), params.Nt)
        
        # load data
        with h5py.File(
            f"data/1d_kWave_BonA_{round(self.params.BonA)}_Nt_{self.params.Nt}_Nx_{self.params.Nx}.mat", "r") as f:
            self.p_fd = np.array(f["sensor_data"]["p"]).T
            self.u_fd = np.array(f["sensor_data"]["ux"]).T
            self.rho_fd = np.array(f["sensor_data"]["rhox"]).T
        
        assert self.p_fd.shape == (self.params.Nx, self.params.Nt), f"Unexpected p_fd shape: {self.p_fd.shape}"
        assert self.u_fd.shape == (self.params.Nx, self.params.Nt), f"Unexpected u_fd shape: {self.u_fd.shape}"
        assert self.rho_fd.shape == (self.params.Nx, self.params.Nt), f"Unexpected rho_fd shape: {self.rho_fd.shape}"

        # normalisation
        self.x_scale = self.x_fd.max()
        self.t_scale = self.t_fd.max()
        self.p_scale = np.std(self.p_fd)
        self.u_scale = np.std(self.u_fd)
        self.rho_scale = np.std(self.rho_fd)

        self.x0 = round((self.params.source_pos-1) * self.params.dx, 4) # source point
        print(f'source position: {self.x0:.4f}')

    def residuals(self, x, t, u, p, rho):
        '''calculte the reisudals of the PDE system:
            r1 = du/dt + (1/rho0) * div_p - S_F
            r2 = drho/dt + (2*rho + rho0) * div_u + u * div_rho - S_M
            r3 = p - c0^2 * (rho + d * div_rho + (BonA/2)*(rho^2)/rho0 - L*rho)
            L = tau * d/dt(-Delta)^(y/2-1) + eta * (-Delta)^((y+1)/2 - 1)
        '''

        dudt = torch.autograd.grad(u, t, torch.ones_like(u), create_graph=True)[0]
        drhodt = torch.autograd.grad(rho, t, torch.ones_like(rho), create_graph=True)[0]

        div_p  = torch.autograd.grad(p, x, torch.ones_like(p), create_graph=True)[0]
        div_u   = torch.autograd.grad(u, x, torch.ones_like(u), create_graph=True)[0]
        div_rho = torch.autograd.grad(rho, x, torch.ones_like(rho), create_graph=True)[0]

        # x1 = x.squeeze(-1)
        # u1 = u.squeeze(-1)

        # if self.params.tau != 0.0 or self.params.eta != 0.0:
        #     lap_frac_y1  = self._fractional_laplacian_1d(u1, x1, self.params.y/2 - 1)
        #     lap_frac_y2 = self._fractional_laplacian_1d(u1, x1, (self.params.y+1)/2 - 1)
        #     t1 = t.squeeze(-1)
        #     L1 = (self.params.tau * torch.autograd.grad(lap_frac_y1, t1, torch.ones_like(lap_frac_y1), create_graph=True)[0] 
        #           + self.params.eta * lap_frac_y2) # need to be fix
        #     L = L1.view(-1, 1)
        # else:
        #     L = torch.zeros_like(u)

        # SF_val = self.S_F(x, t)
        SM_val = self.S_M(x, t)

        r1 = dudt + (1.0/self.params.rho0) * div_p
        r2 = drhodt + (2*rho+self.params.rho0) * div_u + u*div_rho - SM_val
        # r3 = p - self.params.c0**2 * (rho + self.params.d*div_rho + (self.params.BonA/2) * (rho**2)/self.params.rho0 - L*rho)
        r3 = p - self.params.c0**2 * rho  # linear case

        return r1, r2, r3

    def residuals_scaled(self, x_hat, t_hat, u_hat, p_hat, rho_hat):
        du_dthat = torch.autograd.grad(u_hat, t_hat, torch.ones_like(u_hat), create_graph=True)[0]
        drho_dthat = torch.autograd.grad(rho_hat, t_hat, torch.ones_like(rho_hat), create_graph=True)[0]
        dp_dxhat = torch.autograd.grad(p_hat, x_hat, torch.ones_like(p_hat), create_graph=True)[0]
        du_dxhat = torch.autograd.grad(u_hat, x_hat, torch.ones_like(u_hat), create_graph=True)[0]
        drho_dxhat = torch.autograd.grad(rho_hat, x_hat, torch.ones_like(rho_hat), create_graph=True)[0]

        dudt = self.u_scale / self.t_scale * du_dthat
        drhodt = self.rho_scale / self.t_scale * drho_dthat
        div_p = self.p_scale / self.x_scale * dp_dxhat
        div_u = self.u_scale / self.x_scale * du_dxhat
        div_rho = self.rho_scale / self.x_scale * drho_dxhat

        u = u_hat * self.u_scale
        p = p_hat * self.p_scale
        rho = rho_hat * self.rho_scale

        x = x_hat * self.x_scale
        t = t_hat * self.t_scale

        # SF_val = self.S_F(x, t)
        SM_val = self.S_M(x, t)

        r1 = dudt + (1.0 / self.params.rho0) * div_p
        r2 = drhodt + (2*rho + self.params.rho0) * div_u + u * div_rho - SM_val
        # r3 = p - self.params.c0**2 * (rho + self.params.d * div_rho + (self.params.BonA / 2) * rho**2 / self.params.rho0)
        r3 = p - self.params.c0**2 * rho  # linear case

        return r1, r2, r3
        
    def scale(self, x=None, t=None, u=None, p=None, rho=None):
        '''scale x, t, u, p, rho to x_hat, t_hat, u_hat, p_hat, rho_hat'''
        x_hat = x / self.x_scale if x is not None else None
        t_hat = t / self.t_scale if t is not None else None
        u_hat = u / self.u_scale if u is not None else None
        p_hat = p / self.p_scale if p is not None else None
        rho_hat = rho / self.rho_scale if rho is not None else None
        return x_hat, t_hat, u_hat, p_hat, rho_hat
    
    def rescale(self, x_hat=None, t_hat=None, u_hat=None, p_hat=None, rho_hat=None):
        '''rescale x_hat, t_hat, u_hat, p_hat, rho_hat to x, t, u, p, rho'''
        x = x_hat * self.x_scale if x_hat is not None else None
        t = t_hat * self.t_scale if t_hat is not None else None
        u = u_hat * self.u_scale if u_hat is not None else None
        p = p_hat * self.p_scale if p_hat is not None else None
        rho = rho_hat * self.rho_scale if rho_hat is not None else None
        return x, t, u, p, rho

    # def S_F(self, x, t):      
    #     return torch.zeros_like(x)

    def S_M(self, x, t):
        mask = (x == self.x0).float()
        return mask * 2 / self.params.c0 / self.params.dx * self.params.p0 * torch.sin(2 * np.pi * self.params.source_freq * t) 
    
    def _fractional_laplacian_1d(self, f, x, s):
        N = x.shape[0]
        dx = (x[1] - x[0]).item()
        
        f_hat = torch.fft.fft(f)
        k = 2 * torch.pi * torch.fft.fftfreq(N, dx)
        factor = torch.abs(k)**(2*s)
        f_hat_frac = factor * f_hat
        
        f_frac = torch.real(torch.fft.ifft(f_hat_frac))
        
        return f_frac

    def sample_batch(self, N, device):
        ix = np.random.randint(0, self.params.Nx, N)
        it = np.random.randint(0, self.params.Nt, N)

        x_hat, t_hat, u_hat, p_hat, rho_hat = self.scale(x=self.x_fd[ix], t=self.t_fd[it], u=self.u_fd[ix, it], p=self.p_fd[ix, it], rho=self.rho_fd[ix, it])

        X = torch.tensor(np.stack([x_hat, t_hat], axis=1), dtype=torch.float32, device=device)
        Y = torch.tensor(np.stack([u_hat, rho_hat, p_hat], axis=1), dtype=torch.float32, device=device)
        return X, Y

def simulate_1d_linear_wave_propagation(params: LinearHomo1D = LinearHomo1D(), N_sample_pde=500, N_sample_src=500, N_sample_s=500, test=False, lambda_PDE=1):
    '''
    N_sample_pde: (int) the number of sampled points for computing MSE_PDE. 
    N_sample_src: (int) the number of sampled points for computing MSE_PDE_src.
    N_sample_s: (int) the number of sampled points for computing MSE_S (supervised learning).
    test: (bool) whether to run a quick test or the full training.
    t_trial: (float) the time step at which to plot the solution. 
    x_trial: (float) the spatial location at which to plot the solution. 
    lambda_PDE: (float) the hyperparameter for balancing two terms in the loss function.
    '''
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))

    torch.manual_seed(123)
    np.random.seed(123)

    pinn = MultiOutputFFN(in_dim=2, n_freq=64, hidden=128, layers=4).to(device)
    simulation = WavePropagationModel1D(params)

    def plot(plot_options=plot_options(), save=False):
        if plot_options.t_trial is not None:
            x_plot = torch.tensor(simulation.x_fd, dtype=torch.float32, device=device).unsqueeze(1)
            t_plot = torch.full_like(x_plot, float(plot_options.t_trial), device=device)

            x_plot_hat, t_plot_hat, _, _, _ = simulation.scale(x=x_plot, t=t_plot)
            xt_plot_hat = torch.cat([x_plot_hat, t_plot_hat], dim=1)

            with torch.no_grad():
                pred_plot_hat = pinn(xt_plot_hat)
                p_pred_x_hat = pred_plot_hat[:, 2].cpu().numpy()
                p_pred_x = p_pred_x_hat * simulation.p_scale

            it = int(np.argmin(np.abs(simulation.t_fd - float(plot_options.t_trial))))
            p_fd_line = simulation.p_fd[:, it]
            
            plot_2d_fixed_t(simulation.x_fd, p_pred_x, p_fd_line, i, it*params.dt, save=save)

        if plot_options.x_trial:
            t_plot = torch.tensor(simulation.t_fd, dtype=torch.float32, device=device).unsqueeze(1)
            x_plot = torch.full_like(t_plot, float(params.x), device=device)

            x_plot_hat, t_plot_hat, _, _, _ = simulation.scale(x=x_plot, t=t_plot)
            xt_plot_hat = torch.cat([x_plot_hat, t_plot_hat], dim=1)

            with torch.no_grad():
                pred_plot_hat = pinn(xt_plot_hat)
                p_pred_t_hat = pred_plot_hat[:, 2].cpu().numpy()
                p_pred_t = p_pred_t_hat * simulation.p_scale

            ix = int(np.argmin(np.abs(simulation.x_fd - float(params.x))))  
            p_fd_line = simulation.p_fd[ix, :] 

            plot_2d_fixed_x(simulation.t_fd, p_pred_t, p_fd_line, i, params.x, save=save)
        
        if plot_options.full_plot:
            pinn.eval()
            with torch.no_grad():
                Xg, Tg = np.meshgrid(simulation.x_fd, simulation.t_fd, indexing="ij")
                xt_full = torch.tensor(np.stack([Xg.ravel() / simulation.x_scale, Tg.ravel() / simulation.t_scale], axis=1), dtype=torch.float32, device=device)                
                
                pred = pinn(xt_full).cpu().numpy()

                u_pred = pred[:, 0].reshape(params.Nx, params.Nt) * simulation.u_scale
                rho_pred = pred[:, 1].reshape(params.Nx, params.Nt) * simulation.rho_scale
                p_pred = pred[:, 2].reshape(params.Nx, params.Nt)

                plot_3d(Xg, Tg, simulation.p_fd, p_pred, i, label='p', save=save)
                plot_3d(Xg, Tg, simulation.u_fd, u_pred, i, label='u', save=save)
                plot_3d(Xg, Tg, simulation.rho_fd, rho_pred, i, label='rho', save=save)

            pinn.train()
        
        # if plot_options.wavefront: 
            # pinn.eval()
            # # Characteristic line: x = c0 * t
            # t_mendousse = t_mendousse_np.flatten()
            # x_mendousse = params.c0 * t_mendousse

            # # Keep only points inside spatial domain
            # valid_mask = (
            #     (x_mendousse >= simulation.x_fd[0]) &
            #     (x_mendousse <= simulation.x_fd[-1])
            # )

            # x_mendousse_plot = x_mendousse[valid_mask]
            # t_mendousse_plot = t_mendousse[valid_mask]

            # if len(x_mendousse_plot) > 0:
            #     # Convert to tensors
            #     x_tensor = torch.tensor(x_mendousse_plot, dtype=torch.float32, device=device).unsqueeze(1)
            #     t_tensor = torch.tensor(t_mendousse_plot, dtype=torch.float32, device=device).unsqueeze(1)

            #     x_hat, t_hat, _, _, _ = simulation.scale(x=x_tensor, t=t_tensor)
            #     xt_hat = torch.cat([x_hat, t_hat], dim=1)

            #     with torch.no_grad():
            #         pred_hat = pinn(xt_hat)
            #         p_pinn_hat = pred_hat[:, 2]
            #         p_pinn = (p_pinn_hat * simulation.p_scale).cpu().numpy()

            #     # Interpolate mendousse Mendousse solution
            #     # Exact solution given vs time → map to x=c0*t
            #     p_mendousse_interp = np.interp(
            #         x_mendousse_plot,
            #         params.c0 * t_mendousse_np.flatten(),
            #         p_mendousse_np.flatten()
            #     )
            #     plot_2d_mendousse(x_mendousse_plot, p_pinn, p_mendousse_interp, i)
    
    optimiser = torch.optim.Adam(pinn.parameters(), lr=1e-3)

    steps = 1501 if test else 100001
    interval = 500 if test else 5000
    
    # start training
    if torch.cuda.is_available():
        torch.cuda.synchronize()

    plot_time = 0.0
    start_time = time.time()

    # first part of training (only MSE_S)
    for i in range(int(0.5*(steps-1))):
        optimiser.zero_grad()

        # compute MSE_S
        X, Y = simulation.sample_batch(N_sample_s, device)
        pred = pinn(X)

        loss_u = nn.MSELoss()(pred[:, 0], Y[:, 0])
        loss_rho = nn.MSELoss()(pred[:, 1], Y[:, 1])
        loss_p = nn.MSELoss()(pred[:, 2], Y[:, 2])

        loss = loss_u + loss_rho + loss_p
        loss.backward()
        optimiser.step()

        # plot the result as training progresses
        if i % interval == 0:
            if torch.cuda.is_available():
                torch.cuda.synchronize()

            end_time = time.time()- plot_time

            print(
                f"Step {i:5d} | "
                f"Accumulated time used {end_time - start_time:.2f} seconds \n"
                f"Total Loss {loss.item():.4e} | "
                f"Loss on u {loss_u.item():.4e} | "
                f"Loss on rho {loss_rho.item():.4e} | "
                f"Loss on p {loss_p.item():.4e} "            
                ) 
            
            plot_start_time = time.time()
            plot(save=True)
            plot_time = time.time() - plot_start_time
            
            torch.save({
                'step': i,
                'model_state_dict': pinn.state_dict(),
                'optimizer_state_dict': optimiser.state_dict(),
            }, f'checkpoint/checkpoint_{i}.pt')

def test_pinn(params: LinearHomo1D = LinearHomo1D(), N_sample_pde=500, N_sample_src=500, N_sample_s=500, lambda_PDE=1): 
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))
    
    simulation = WavePropagationModel1D(params)
    start_time = time.time()
    plot_time = 0.0

    checkpoint = torch.load('checkpoint_20000.pt')

    pinn = MultiOutputFFN(in_dim=2, n_freq=64, hidden=128, layers=4).to(device)
    pinn.load_state_dict(checkpoint['model_state_dict'])
    optimiser = torch.optim.Adam(pinn.parameters(), lr=1e-3)
    optimiser.load_state_dict(checkpoint['optimizer_state_dict'])
    i = checkpoint['step']

    def plot(plot_options=plot_options(), save=False):
        if plot_options.t_trial is not None:
            x_plot = torch.tensor(simulation.x_fd, dtype=torch.float32, device=device).unsqueeze(1)
            t_plot = torch.full_like(x_plot, float(plot_options.t_trial), device=device)

            x_plot_hat, t_plot_hat, _, _, _ = simulation.scale(x=x_plot, t=t_plot)
            xt_plot_hat = torch.cat([x_plot_hat, t_plot_hat], dim=1)

            with torch.no_grad():
                pred_plot_hat = pinn(xt_plot_hat)
                p_pred_x_hat = pred_plot_hat[:, 2].cpu().numpy()
                p_pred_x = p_pred_x_hat * simulation.p_scale

            it = int(np.argmin(np.abs(simulation.t_fd - float(plot_options.t_trial))))
            p_fd_line = simulation.p_fd[:, it]
            
            plot_2d_fixed_t(simulation.x_fd, p_pred_x, p_fd_line, i, it*params.dt, save=save)

        if plot_options.x_trial:
            t_plot = torch.tensor(simulation.t_fd, dtype=torch.float32, device=device).unsqueeze(1)
            x_plot = torch.full_like(t_plot, float(params.x), device=device)

            x_plot_hat, t_plot_hat, _, _, _ = simulation.scale(x=x_plot, t=t_plot)
            xt_plot_hat = torch.cat([x_plot_hat, t_plot_hat], dim=1)

            with torch.no_grad():
                pred_plot_hat = pinn(xt_plot_hat)
                p_pred_t_hat = pred_plot_hat[:, 2].cpu().numpy()
                p_pred_t = p_pred_t_hat * simulation.p_scale

            ix = int(np.argmin(np.abs(simulation.x_fd - float(params.x))))  
            p_fd_line = simulation.p_fd[ix, :] 

            plot_2d_fixed_x(simulation.t_fd, p_pred_t, p_fd_line, i, params.x, lambda_PDE=lambda_PDE, save=save)
            
        if plot_options.full_plot:
            pinn.eval()
            with torch.no_grad():
                Xg, Tg = np.meshgrid(simulation.x_fd, simulation.t_fd, indexing="ij")
                xt_full = torch.tensor(np.stack([Xg.ravel() / simulation.x_scale, Tg.ravel() / simulation.t_scale], axis=1), dtype=torch.float32, device=device)                
                
                pred = pinn(xt_full).cpu().numpy()

                u_pred = pred[:, 0].reshape(params.Nx, params.Nt) * simulation.u_scale
                rho_pred = pred[:, 1].reshape(params.Nx, params.Nt) * simulation.rho_scale
                p_pred = pred[:, 2].reshape(params.Nx, params.Nt)

                plot_3d(Xg, Tg, simulation.p_fd, p_pred, i, label='p', save=save)
                plot_3d(Xg, Tg, simulation.u_fd, u_pred, i, label='u', save=save)
                plot_3d(Xg, Tg, simulation.rho_fd, rho_pred, i, label='rho', save=save)

            pinn.train()

    steps =  50002
    interval = 5000

    plot(save=True)
    # # change learning rate properly
    # for param_group in optimiser.param_groups:
    #     param_group['lr'] = 1e-4

    # second part of training (MSE_S + MSE_PDE)
    for i in range(int(0.5*(steps-1)), steps):
        optimiser.zero_grad()

        # compute MSE_PDE
        x_physics = params.x_end * torch.rand(N_sample_pde, 1, device=device)
        t_physics = params.t_end * torch.rand(N_sample_pde, 1, device=device)
        x_physics.requires_grad_(True)
        t_physics.requires_grad_(True)

        x_physics_hat, t_physics_hat, _, _, _ = simulation.scale(x=x_physics, t=t_physics)
        xt_physics_hat = torch.cat([x_physics_hat, t_physics_hat], dim=1)

        pred_physics = pinn(xt_physics_hat)
        u_physics_hat = pred_physics[:,0:1]
        rho_physics_hat = pred_physics[:,1:2]
        p_physics_hat = pred_physics[:,2:3]
            
        r1_ph, r2_ph, r3_ph = simulation.residuals_scaled(x_physics_hat, t_physics_hat, u_physics_hat, p_physics_hat, rho_physics_hat)
        MSE_PDE = (r1_ph**2 + r2_ph**2 + r3_ph**2).mean()     

        # # compute MSE_PDE at source points
        # x_src = torch.full((N_sample_src, 1), simulation.x0, device=device, requires_grad=True)
        # t_src = torch.rand(N_sample_src, 1, device=device, requires_grad=True)* i/steps * params.t_end
        
        # x_src_hat, t_src_hat, _, _, _ = simulation.scale(x=x_src, t=t_src)
        # xt_src_hat = torch.cat([x_src_hat, t_src_hat], dim=1)

        # pred_src = pinn(xt_src_hat)
        # u_src_hat = pred_src[:,0:1]
        # rho_src_hat = pred_src[:,1:2]
        # p_src_hat = pred_src[:,2:3]

        # # _, _, u_src, p_src, rho_src = simulation.rescale(h_hat=u_src_hat, p_hat=p_src_hat, rho_hat=rho_src_hat)

        # r1_src, r2_src, r3_src = simulation.residuals_scaled(x_src_hat, t_src_hat, u_src_hat, p_src_hat, rho_src_hat)
        # MSE_PDE_src = (r1_src**2 + r2_src**2 + r3_src**2).mean()
        MSE_PDE_src = 0.0

        # compute MSE_S
        X, Y = simulation.sample_batch(N_sample_s, device)
        pred = pinn(X)

        loss_u = nn.MSELoss()(pred[:, 0], Y[:, 0])
        loss_rho = nn.MSELoss()(pred[:, 1], Y[:, 1])
        loss_p = nn.MSELoss()(pred[:, 2], Y[:, 2])

        MSE_S = loss_u + loss_rho + loss_p
        
        # total loss
        loss = lambda_PDE * (MSE_PDE + MSE_PDE_src) + MSE_S
        loss.backward()
        optimiser.step()

        # plot the result as training progresses
        if i % interval == 0:
            if torch.cuda.is_available():
                torch.cuda.synchronize()

            end_time = time.time() - plot_time

            print(
                f"Step {i:5d} | "
                f"Accumulated time used {end_time - start_time:.2f} seconds \n"
                f"Total Loss {loss.item():.4e} | "
                f"Loss on u {loss_u.item():.4e} | "
                f"Loss on rho {loss_rho.item():.4e} | "
                f"Loss on p {loss_p.item():.4e} | "
                f"Loss on PDE {MSE_PDE.item():.4e} | "
                # f"Loss on PDE_src {MSE_PDE_src.item():.4e}  "
                f'r1 {r1_ph.mean().item():.4e}, r2 {r2_ph.mean().item():.4e}, r3 {r3_ph.mean().item():.4e}'
            )

            plot_start_time = time.time()
            plot(save=True)
            plot_time = time.time() - plot_start_time

            torch.save({
                'step': i,
                'model_state_dict': pinn.state_dict(),
                'optimizer_state_dict': optimiser.state_dict(),
            }, f'checkpoint/checkpoint_{i}_lambda_{lambda_PDE}.pt')

if __name__ == "__main__":
    # simulate_1d_linear_wave_propagation(N_sample_s=2048, test=False)
    test_pinn(N_sample_pde=2048, N_sample_s=2048, lambda_PDE=1e-15)
    test_pinn(N_sample_pde=2048, N_sample_s=2048, lambda_PDE=1e-14)
    test_pinn(N_sample_pde=2048, N_sample_s=2048, lambda_PDE=1e-13)
    test_pinn(N_sample_pde=2048, N_sample_s=2048, lambda_PDE=1e-12)
    test_pinn(N_sample_pde=2048, N_sample_s=2048, lambda_PDE=1e-11)