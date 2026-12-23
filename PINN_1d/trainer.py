import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt

from .model import *
from .solver import WavePropagation1D
from lambda_values import LambdaOptions

class PINNTrainer(): 
    def __init__(self, params, load_path=None):
        self.params = params
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print("Using device:", self.device)
        if torch.cuda.is_available():
            print("GPU:", torch.cuda.get_device_name(0))
        self.solver = WavePropagation1D(params, load_path=load_path)

    def get_pinn(self, model='FFE', lr=1e-3, in_dim=2, n_freq=64, hidden=128, layers=4, scale=10.0):
        if model == 'FFE': 
            return self.get_pinn_FFE(lr=lr, in_dim=in_dim, n_freq=n_freq, hidden=hidden, layers=layers, scale=scale)
        elif model == 'SIREN': 
            return self.get_pinn_SIREN(lr=lr, in_dim=in_dim, hidden=hidden, layers=layers)
        elif model == 'FCN': 
            return self.get_pinn_FCN(lr=lr, in_dim=in_dim, hidden=hidden, layers=layers)
        # elif model == 'FFE_coupled': 
        #     return self.get_pinn_FFE_coupled(lr=lr, scale=scale)
        else: 
            raise ValueError(f"Model {model} not supported. Choose from 'FFE', 'SIREN', or 'FCN'.")

    def get_pinn_FFE(self, lr, in_dim=2, n_freq=64, hidden=128, layers=4, scale=10.0): 
        '''initialise PINN with Fourier feature encoding.'''
        pinn = FourierPINN(in_dim=in_dim, n_freq=n_freq, hidden=hidden, layers=layers, scale=scale).to(self.device)
        optimiser = torch.optim.Adam(pinn.parameters(), lr=lr, amsgrad=True)
        return pinn, optimiser
    
    def get_pinn_FCN(self, lr, in_dim=2, hidden=128, layers=4): 
        '''initialise stardard PINN without Fourier feature encoding.'''
        pinn = StandardPINN(in_dim=in_dim, hidden=hidden, layers=layers).to(self.device)
        optimiser = torch.optim.Adam(pinn.parameters(), lr=lr, amsgrad=True)
        return pinn, optimiser
    
    def get_pinn_SIREN(self, lr, in_dim=2, hidden=128, layers=4): 
        '''initialise PINN with sine activation function (SIREN).'''
        pinn = SIRENPINN(in_dim=in_dim, hidden=hidden, layers=layers).to(self.device)
        optimiser = torch.optim.Adam(pinn.parameters(), lr=lr, amsgrad=True)
        return pinn, optimiser

    def get_pinn_FFE_coupled(self, lr, in_dim=2, n_freq=64, hidden=128, layers=4, scale=10.0):
        '''initialise PINN with Fourier feature encoding and coupled output heads.'''
        pinn = FourierPINN_coupled(in_dim=in_dim, n_freq=n_freq, hidden=hidden, layers=layers, scale=scale).to(self.device)
        optimiser = torch.optim.Adam(pinn.parameters(), lr=lr, amsgrad=True)
        return pinn, optimiser

    def load_pinn(self, load_path=None, model='FFE', lr=1e-3):
        if load_path: 
            checkpoint = torch.load(load_path, map_location=self.device, weights_only=True)
        else: 
            raise ValueError("load_path and lr must not be None.")

        if model == 'FFE': 
            pinn = FourierPINN(in_dim=2, n_freq=64, hidden=128, layers=4).to(self.device)
        elif model == 'SIREN': 
            pinn = SIRENPINN(in_dim=2, hidden=128, layers=4).to(self.device)
        elif model == 'FCN': 
            pinn = StandardPINN(in_dim=2, hidden=128, layers=4).to(self.device)
        
        pinn.load_state_dict(checkpoint['model_state_dict'])
        optimiser = torch.optim.Adam(
            pinn.parameters(),
            lr=lr,
            amsgrad=True,
        )
        optimiser.load_state_dict(checkpoint['optimizer_state_dict'])
        i = checkpoint['step']
        accumulated_time = checkpoint['accumulated_time']

        print(f"Loading checkpoint from step {i} with model {model} successfully!")

        return pinn, optimiser, i, accumulated_time
    
    def load_residuals(self, load_path=None):
        if load_path is not None: 
            loss_checkpoint = torch.load(load_path, map_location=torch.device('cpu'))
            # print(loss_checkpoint.keys())
        else: 
            raise ValueError("load_path must not be None")
        
        mse_r1_history = loss_checkpoint['mse_r1_history']
        mse_r2_history = loss_checkpoint['mse_r2_history']
        mse_r3_history = loss_checkpoint['mse_r3_history']

        return mse_r1_history, mse_r2_history, mse_r3_history
    
    def load_data_loss(self, load_path=None): 
        if load_path is not None: 
            loss_checkpoint = torch.load(load_path, map_location=torch.device('cpu'))
            # print(loss_checkpoint.keys())
        else: 
            raise ValueError("load_path must not be None")
        
        mse_u_history = loss_checkpoint['mse_u_history']
        mse_rho_history = loss_checkpoint['mse_rho_history']
        mse_p_history = loss_checkpoint['mse_p_history']

        return mse_u_history, mse_rho_history, mse_p_history
            
    def load_relative_error(self, load_path=None):
        if load_path is not None: 
            loss_checkpoint = torch.load(load_path, map_location=torch.device('cpu'))
            # print(loss_checkpoint.keys())
        else: 
            raise ValueError("load_path must not be None")
        
        rel_u_history = loss_checkpoint['rel_u_history']
        rel_rho_history = loss_checkpoint['rel_rho_history']
        rel_p_history = loss_checkpoint['rel_p_history']

        return rel_u_history, rel_rho_history, rel_p_history

    def load_relative_error_test(self, load_path=None):
        if load_path is not None: 
            loss_checkpoint = torch.load(load_path, map_location=torch.device('cpu'))
            # print(loss_checkpoint.keys())
        else: 
            raise ValueError("load_path must not be None")
        
        rel_u_test_history = loss_checkpoint['rel_u_test_history']
        rel_rho_test_history = loss_checkpoint['rel_rho_test_history']
        rel_p_test_history = loss_checkpoint['rel_p_test_history']
        
        rel_u_val_history = loss_checkpoint['rel_u_val_history']
        rel_rho_val_history = loss_checkpoint['rel_rho_val_history']
        rel_p_val_history = loss_checkpoint['rel_p_val_history']

        return rel_u_test_history, rel_rho_test_history, rel_p_test_history, rel_u_val_history, rel_rho_val_history, rel_p_val_history
    
    def load_test_val_loss(self, load_path=None):
        if load_path is not None: 
            loss_checkpoint = torch.load(load_path, map_location=torch.device('cpu'))
            # print(loss_checkpoint.keys())
        else: 
            raise ValueError("load_path must not be None")
        
        mse_test_history = loss_checkpoint['mse_s_test_history']
        mse_val_history = loss_checkpoint['mse_s_val_history']

        return mse_test_history, mse_val_history

    def load_full_loss(self, load_path=None):
        if load_path is not None: 
            loss_checkpoint = torch.load(load_path, map_location=torch.device('cpu'))
            # print(loss_checkpoint.keys())
        else: 
            raise ValueError("load_path must not be None")
        
        mse_s_test_history = loss_checkpoint['mse_s_test_history']
        mse_u_test_history = loss_checkpoint['mse_u_test_history']
        mse_rho_test_history = loss_checkpoint['mse_rho_test_history']
        mse_p_test_history = loss_checkpoint['mse_p_test_history']

        mse_s_val_history = loss_checkpoint['mse_s_val_history']
        mse_u_val_history = loss_checkpoint['mse_u_val_history']
        mse_rho_val_history = loss_checkpoint['mse_rho_val_history']
        mse_p_val_history = loss_checkpoint['mse_p_val_history']

        rel_u_test_history = loss_checkpoint['rel_u_test_history']
        rel_rho_test_history = loss_checkpoint['rel_rho_test_history']
        rel_p_test_history = loss_checkpoint['rel_p_test_history']

        rel_u_val_history = loss_checkpoint['rel_u_val_history']
        rel_rho_val_history = loss_checkpoint['rel_rho_val_history']
        rel_p_val_history = loss_checkpoint['rel_p_val_history']

        mse_r1_history = loss_checkpoint['mse_r1_history']
        mse_r2_history = loss_checkpoint['mse_r2_history']
        mse_r3_history = loss_checkpoint['mse_r3_history']
        mse_r_history = loss_checkpoint['mse_r_history']

        return (
            mse_s_test_history,
            mse_u_test_history,
            mse_rho_test_history,
            mse_p_test_history,

            mse_s_val_history,
            mse_u_val_history,
            mse_rho_val_history,
            mse_p_val_history,

            rel_u_test_history,
            rel_rho_test_history,
            rel_p_test_history,

            rel_u_val_history,
            rel_rho_val_history,
            rel_p_val_history,

            mse_r1_history,
            mse_r2_history,
            mse_r3_history,
            mse_r_history,
        )

    def load_PDE_second_order_loss(self, load_path=None):
        if load_path is not None: 
            loss_checkpoint = torch.load(load_path, map_location=torch.device('cpu'))
            # print(loss_checkpoint.keys())
        else: 
            raise ValueError("load_path must not be None")
        
        mse_s_history = loss_checkpoint['mse_s_history']
        mse_u_history = loss_checkpoint['mse_u_history']
        mse_rho_history = loss_checkpoint['mse_rho_history']
        mse_p_history = loss_checkpoint['mse_p_history']

        rel_u_history = loss_checkpoint['rel_u_history']
        rel_rho_history = loss_checkpoint['rel_rho_history']
        rel_p_history = loss_checkpoint['rel_p_history']

        mse_r_history = loss_checkpoint['mse_r_history']

        return mse_s_history, mse_u_history, mse_rho_history, mse_p_history, rel_u_history, rel_rho_history, rel_p_history, mse_r_history
    
    def load_PDE_second_order_src_loss(self, load_path=None):
        if load_path is not None: 
            loss_checkpoint = torch.load(load_path, map_location=torch.device('cpu'))
            # print(loss_checkpoint.keys())
        else: 
            raise ValueError("load_path must not be None")
        
        mse_r_history = loss_checkpoint['mse_r_history']
        mse_r_src_history = loss_checkpoint['mse_r_src_history']

        return mse_r_history, mse_r_src_history
            
    def load_PDE_first_order_loss(self, load_path=None):
        if load_path is not None: 
            loss_checkpoint = torch.load(load_path, map_location=torch.device('cpu'))
            # print(loss_checkpoint.keys())
        else: 
            raise ValueError("load_path must not be None")
        
        mse_s_history = loss_checkpoint['mse_s_history']
        mse_u_history = loss_checkpoint['mse_u_history']
        mse_rho_history = loss_checkpoint['mse_rho_history']
        mse_p_history = loss_checkpoint['mse_p_history']

        rel_u_history = loss_checkpoint['rel_u_history']
        rel_rho_history = loss_checkpoint['rel_rho_history']
        rel_p_history = loss_checkpoint['rel_p_history']

        mse_r1_history = loss_checkpoint['mse_r1_history']
        mse_r2_history = loss_checkpoint['mse_r2_history']
        mse_r3_history = loss_checkpoint['mse_r3_history']

        return mse_s_history, mse_u_history, mse_rho_history, mse_p_history, rel_u_history, rel_rho_history, rel_p_history, mse_r1_history, mse_r2_history, mse_r3_history
    
    def load_PDE_first_order_src_loss(self, load_path=None):
        if load_path is not None: 
            loss_checkpoint = torch.load(load_path, map_location=torch.device('cpu'))
            # print(loss_checkpoint.keys())
        else: 
            raise ValueError("load_path must not be None")
        
        mse_r1_history = loss_checkpoint['mse_r1_history']
        mse_r2_history = loss_checkpoint['mse_r2_history']
        mse_r3_history = loss_checkpoint['mse_r3_history']

        mse_r1_src_history = loss_checkpoint['mse_r1_src_history']
        mse_r2_src_history = loss_checkpoint['mse_r2_src_history']
        mse_r3_src_history = loss_checkpoint['mse_r3_src_history']

        return mse_r1_history, mse_r2_history, mse_r3_history, mse_r1_src_history, mse_r2_src_history, mse_r3_src_history

    def get_full_residuals(self, steps): 
        '''prelocate full residuals'''
        mse_s_history = [0.0] * (steps - 1)
        mse_r1_history = [0.0] * (steps - 1)
        mse_r2_history = [0.0] * (steps - 1)
        mse_r3_history = [0.0] * (steps - 1)
        mse_r1_src_history = [0.0] * (steps - 1)
        mse_r2_src_history = [0.0] * (steps - 1)
        mse_r3_src_history = [0.0] * (steps - 1)
        mse_src_history = [0.0] * (steps - 1)

        return mse_s_history, mse_r1_history, mse_r2_history, mse_r3_history, mse_r1_src_history, mse_r2_src_history, mse_r3_src_history, mse_src_history

    def load_full_residuals(self, load_path=None):
        if load_path is None:
            raise ValueError("load_path must not be None")

        loss_checkpoint = torch.load(load_path, map_location=torch.device('cpu'))

        mse_s_history = loss_checkpoint['mse_s_history']
        mse_pde_history = loss_checkpoint['mse_pde_history']
        mse_src_history = loss_checkpoint['mse_src_history']
        mse_pde_src_history = loss_checkpoint['mse_pde_src_history']
        mse_s_history = loss_checkpoint['mse_s_history']
        mse_pde_history = loss_checkpoint['mse_pde_history']
        mse_pde_src_history = loss_checkpoint['mse_pde_src_history']
        r1_ph_history = ['r1_ph_history']
        r2_ph_history = ['r2_ph_history']
        r3_ph_history = ['r3_ph_history']
        r1_src_history = ['r1_src_history']
        r2_src_history = ['r2_src_history']
        r3_src_history = ['r3_src_history']
        return mse_s_history, mse_pde_history, mse_src_history, mse_pde_src_history, r1_ph_history, r2_ph_history, r3_ph_history, r1_src_history, r2_src_history, r3_src_history
    
    def plot_checkpoint(self, pinn, i, save=False, path=None):    
        self.solver.plot_model_result(pinn=pinn, step=i, save=save, save_path=path)

    def save_checkpoint(self, pinn, optimiser, i, accumulated_time, path=None):
        if path is None: 
            path = f"checkpoint/loss_checkpoint_{i}.pt"
        torch.save({
            'step': i,
            'model_state_dict': pinn.state_dict(),
            'optimizer_state_dict': optimiser.state_dict(),
            'accumulated_time': accumulated_time,
        }, path)
    
    def save_mse(self, i, mse_s_history, mse_pde_history, mse_src_history, mse_pde_src_history, save_path): 
        torch.save({
            'step': i, 
            'mse_s_history': mse_s_history,
            'mse_pde_history': mse_pde_history,
            'mse_src_history': mse_src_history,
            'mse_pde_src_history': mse_pde_src_history,    
        }, save_path)

    # def save_full_residuals(self, i, mse_s_history, mse_r1_history, mse_r2_history, mse_r3_history, mse_r1_src_history, mse_r2_src_history, mse_r3_src_history, mse_src_history, save_path): 
    #     torch.save({
    #         'step': i, 
    #         'mse_s_history': mse_s_history,
    #         'mse_src_history': mse_src_history,
    #         'mse_r1_history': mse_r1_history,
    #         'mse_r2_history': mse_r2_history,
    #         'mse_r3_history': mse_r3_history,
    #         'mse_r1_src_history': mse_r1_src_history,
    #         'mse_r2_src_history': mse_r2_src_history,
    #         'mse_r3_src_history': mse_r3_src_history,        
    #     }, save_path)

    def get_lr(self, step, transition, width, lr_start, lr_end):
        s = 1 / (1 + np.exp(-(step - transition) / width))
        log_lr = np.log10(lr_start) * (1 - s) + np.log10(lr_end) * s
        return 10 ** log_lr

    def relative_l2_error(self, pred, true, eps=1e-12):
        return torch.norm(pred - true) / (torch.norm(true) + eps)

    def compute_boundary_loss_with_l2(self, pinn, N_sample_s, time_sampling_ratio): 
        X, Y = self.solver.sample_batch(N_sample_s, self.device, time_sampling_ratio)
        pred = pinn(X)

        loss_u = nn.MSELoss()(pred[:, 0], Y[:, 0])
        loss_rho = nn.MSELoss()(pred[:, 1], Y[:, 1])
        loss_p = nn.MSELoss()(pred[:, 2], Y[:, 2])

        loss = loss_u + loss_rho + loss_p

        rel_u = self.relative_l2_error(pred[:, 0], Y[:, 0])
        rel_rho = self.relative_l2_error(pred[:, 1], Y[:, 1])
        rel_p = self.relative_l2_error(pred[:, 2], Y[:, 2])

        # rescaled_loss_u = torch.mean((pred[:, 0]*self.solver.u_scale - Y[:, 0]*self.solver.u_scale)**2)
        # rescaled_loss_rho = torch.mean((pred[:, 1]*self.solver.rho_scale - Y[:, 1]*self.solver.rho_scale)**2)
        # rescaled_loss_p = torch.mean((pred[:, 2]*self.solver.p_scale - Y[:, 2]*self.solver.p_scale)**2)

        # print(f"Rescaled Loss on u: {rescaled_loss_u.item():.4e} | rho: {rescaled_loss_rho.item():.4e} | p: {rescaled_loss_p.item():.4e}")

        return loss, loss_u, loss_rho, loss_p, rel_u, rel_rho, rel_p

    def compute_boundary_loss_with_l2_test(self, pinn, N_sample_s, train_times): 
        X, Y = self.solver.sample_batch_test(N_sample_s, self.device, train_times)
        pred = pinn(X)

        loss_u = nn.MSELoss()(pred[:, 0], Y[:, 0])
        loss_rho = nn.MSELoss()(pred[:, 1], Y[:, 1])
        loss_p = nn.MSELoss()(pred[:, 2], Y[:, 2])

        loss = loss_u + loss_rho + loss_p

        rel_u = self.relative_l2_error(pred[:, 0], Y[:, 0])
        rel_rho = self.relative_l2_error(pred[:, 1], Y[:, 1])
        rel_p = self.relative_l2_error(pred[:, 2], Y[:, 2])

        # rescaled_loss_u = torch.mean((pred[:, 0]*self.solver.u_scale - Y[:, 0]*self.solver.u_scale)**2)
        # rescaled_loss_rho = torch.mean((pred[:, 1]*self.solver.rho_scale - Y[:, 1]*self.solver.rho_scale)**2)
        # rescaled_loss_p = torch.mean((pred[:, 2]*self.solver.p_scale - Y[:, 2]*self.solver.p_scale)**2)

        # print(f"Rescaled Loss on u: {rescaled_loss_u.item():.4e} | rho: {rescaled_loss_rho.item():.4e} | p: {rescaled_loss_p.item():.4e}")

        return loss, loss_u, loss_rho, loss_p, rel_u, rel_rho, rel_p
    
    def compute_boundary_loss_with_small_domain(self, pinn, N_sample_s, t_range=1000, x_range=100): 
        X, Y = self.solver.sample_batch_small_domain(N_sample_s, self.device, t_range, x_range)
        pred = pinn(X)

        loss_u = nn.MSELoss()(pred[:, 0], Y[:, 0])
        loss_rho = nn.MSELoss()(pred[:, 1], Y[:, 1])
        loss_p = nn.MSELoss()(pred[:, 2], Y[:, 2])

        loss = loss_u + loss_rho + loss_p

        rel_u = self.relative_l2_error(pred[:, 0], Y[:, 0])
        rel_rho = self.relative_l2_error(pred[:, 1], Y[:, 1])
        rel_p = self.relative_l2_error(pred[:, 2], Y[:, 2])

        # rescaled_loss_u = torch.mean((pred[:, 0]*self.solver.u_scale - Y[:, 0]*self.solver.u_scale)**2)
        # rescaled_loss_rho = torch.mean((pred[:, 1]*self.solver.rho_scale - Y[:, 1]*self.solver.rho_scale)**2)
        # rescaled_loss_p = torch.mean((pred[:, 2]*self.solver.p_scale - Y[:, 2]*self.solver.p_scale)**2)

        # print(f"Rescaled Loss on u: {rescaled_loss_u.item():.4e} | rho: {rescaled_loss_rho.item():.4e} | p: {rescaled_loss_p.item():.4e}")

        return loss, loss_u, loss_rho, loss_p, rel_u, rel_rho, rel_p
    
    def compute_boundary_loss(self, pinn, N_sample_s, time_sampling_ratio): 
        X, Y = self.solver.sample_batch(N_sample_s, self.device, time_sampling_ratio)
        pred = pinn(X)

        loss_u = nn.MSELoss()(pred[:, 0], Y[:, 0])
        loss_rho = nn.MSELoss()(pred[:, 1], Y[:, 1])
        loss_p = nn.MSELoss()(pred[:, 2], Y[:, 2])

        loss = loss_u + loss_rho + loss_p

        # rescaled_loss_u = torch.mean((pred[:, 0]*self.solver.u_scale - Y[:, 0]*self.solver.u_scale)**2)
        # rescaled_loss_rho = torch.mean((pred[:, 1]*self.solver.rho_scale - Y[:, 1]*self.solver.rho_scale)**2)
        # rescaled_loss_p = torch.mean((pred[:, 2]*self.solver.p_scale - Y[:, 2]*self.solver.p_scale)**2)

        # print(f"Rescaled Loss on u: {rescaled_loss_u.item():.4e} | rho: {rescaled_loss_rho.item():.4e} | p: {rescaled_loss_p.item():.4e}")

        return loss, loss_u, loss_rho, loss_p

    def compute_boundary_loss_p(self, pinn, N_sample_s, time_sampling_ratio): 
        X, Y = self.solver.sample_batch(N_sample_s, self.device, time_sampling_ratio)
        pred = pinn(X)
        loss_p = nn.MSELoss()(pred[:, 2], Y[:, 2])
        
        return loss_p
        
    def compute_boundary_loss_at_x(self, pinn, x_point):
        t = torch.arange(0, self.params.Nt, device=self.device) * self.params.dt
        t = t.unsqueeze(1)

        x_val = (x_point - 1) * self.params.dx
        x = torch.full_like(t, fill_value=x_val)

        u_true = torch.tensor(self.solver.u_fd[x_point, :], dtype=torch.float32, device=self.device).unsqueeze(1)
        rho_true = torch.tensor(self.solver.rho_fd[x_point, :], dtype=torch.float32, device=self.device).unsqueeze(1)
        p_true = torch.tensor(self.solver.p_fd[x_point, :], dtype=torch.float32, device=self.device).unsqueeze(1)

        x_hat, t_hat, u_hat, p_hat, rho_hat = self.solver.scale(x=x, t=t, u=u_true, p=p_true, rho=rho_true)

        X_hat = torch.cat([x_hat, t_hat], dim=1)
        Y_hat = torch.cat([u_hat, rho_hat, p_hat], dim=1)

        pred = pinn(X_hat)

        loss_u = nn.MSELoss()(pred[:, 0], Y_hat[:, 0])
        loss_rho = nn.MSELoss()(pred[:, 1], Y_hat[:, 1])
        loss_p = nn.MSELoss()(pred[:, 2], Y_hat[:, 2])

        loss = loss_u + loss_rho + loss_p

        return loss, loss_u, loss_rho, loss_p
    
    def compute_linear_first_order_pde_residual(self, pinn, N_sample_pde, x_min, x_max, t_min, t_max): 
        x_physics = x_min + (x_max - x_min) * torch.rand(N_sample_pde, 1, device=self.device)
        t_physics = t_min + (t_max - t_min) * torch.rand(N_sample_pde, 1, device=self.device)
        x_physics.requires_grad_(True)
        t_physics.requires_grad_(True)

        x_physics_hat, t_physics_hat, _, _, _ = self.solver.scale(x=x_physics, t=t_physics)
        xt_physics_hat = torch.cat([x_physics_hat, t_physics_hat], dim=1)

        pred_physics = pinn(xt_physics_hat)
        u_physics_hat = pred_physics[:,0:1]
        rho_physics_hat = pred_physics[:,1:2]
        p_physics_hat = pred_physics[:,2:3]
    
        r1_ph, r2_ph, r3_ph = self.solver.compute_residuals_linear_homo(x_hat=x_physics_hat, t_hat=t_physics_hat, u_hat=u_physics_hat, p_hat=p_physics_hat, rho_hat=rho_physics_hat)

        return (r1_ph**2).mean(), (r2_ph**2).mean(), (r3_ph**2).mean()
    
    def compute_linear_first_order_pde_residual_biased_sampling(self, pinn, N_sample_pde, x_min, x_max, t_min, t_max, u_power=0.1): 
        x_physics = x_min + (x_max - x_min) * torch.rand(N_sample_pde, 1, device=self.device, requires_grad=True)
        
        u = torch.rand(N_sample_pde, 1, device=self.device)
        t_physics = t_min + (t_max - t_min) * u**u_power
        t_physics.requires_grad_(True)

        x_physics_hat, t_physics_hat, _, _, _ = self.solver.scale(x=x_physics, t=t_physics)
        xt_physics_hat = torch.cat([x_physics_hat, t_physics_hat], dim=1)

        pred_physics = pinn(xt_physics_hat)
        u_physics_hat = pred_physics[:,0:1]
        rho_physics_hat = pred_physics[:,1:2]
        p_physics_hat = pred_physics[:,2:3]
    
        r1_ph, r2_ph, r3_ph = self.solver.compute_residuals_linear_homo(x_hat=x_physics_hat, t_hat=t_physics_hat, u_hat=u_physics_hat, p_hat=p_physics_hat, rho_hat=rho_physics_hat)

        return (r1_ph**2).mean(), (r2_ph**2).mean(), (r3_ph**2).mean()

    def compute_nonlinear_first_order_pde_residual(self, pinn, N_sample_pde, x_min, x_max, t_min, t_max): 
        x_physics = x_min + (x_max - x_min) * torch.rand(N_sample_pde, 1, device=self.device)
        t_physics = t_min + (t_max - t_min) * torch.rand(N_sample_pde, 1, device=self.device)
        x_physics.requires_grad_(True)
        t_physics.requires_grad_(True)

        x_physics_hat, t_physics_hat, _, _, _ = self.solver.scale(x=x_physics, t=t_physics)
        xt_physics_hat = torch.cat([x_physics_hat, t_physics_hat], dim=1)

        pred_physics = pinn(xt_physics_hat)
        u_physics_hat = pred_physics[:,0:1]
        rho_physics_hat = pred_physics[:,1:2]
        p_physics_hat = pred_physics[:,2:3]
    
        r1_ph, r2_ph, r3_ph = self.solver.compute_residuals_nonlinear_homo(x_hat=x_physics_hat, t_hat=t_physics_hat, u_hat=u_physics_hat, p_hat=p_physics_hat, rho_hat=rho_physics_hat)

        return (r1_ph**2).mean(), (r2_ph**2).mean(), (r3_ph**2).mean()

    def compute_nonlinear_first_order_pde_residual_biased_sampling(self, pinn, N_sample_pde, x_min, x_max, t_min, t_max, u_power=0.3):
        x_physics = x_min + (x_max - x_min) * torch.rand(N_sample_pde, 1, device=self.device, requires_grad=True)
        
        u = torch.rand(N_sample_pde, 1, device=self.device)
        t_physics = t_min + (t_max - t_min) * u**u_power
        t_physics.requires_grad_(True)

        x_physics_hat, t_physics_hat, _, _, _ = self.solver.scale(x=x_physics, t=t_physics)
        xt_physics_hat = torch.cat([x_physics_hat, t_physics_hat], dim=1)

        pred_physics = pinn(xt_physics_hat)
        u_physics_hat = pred_physics[:,0:1]
        rho_physics_hat = pred_physics[:,1:2]
        p_physics_hat = pred_physics[:,2:3]
    
        r1_ph, r2_ph, r3_ph = self.solver.compute_residuals_nonlinear_homo(x_hat=x_physics_hat, t_hat=t_physics_hat, u_hat=u_physics_hat, p_hat=p_physics_hat, rho_hat=rho_physics_hat)

        return (r1_ph**2).mean(), (r2_ph**2).mean(), (r3_ph**2).mean()

    def compute_damping_first_order_pde_residual(self, pinn, N_sample_pde, x_min, x_max, t_min, t_max, plus_attenuation=False): 
        x_physics = x_min + (x_max - x_min) * torch.rand(N_sample_pde, 1, device=self.device)
        t_physics = t_min + (t_max - t_min) * torch.rand(N_sample_pde, 1, device=self.device)
        x_physics.requires_grad_(True)
        t_physics.requires_grad_(True)

        x_physics_hat, t_physics_hat, _, _, _ = self.solver.scale(x=x_physics, t=t_physics)
        xt_physics_hat = torch.cat([x_physics_hat, t_physics_hat], dim=1)

        pred_physics = pinn(xt_physics_hat)
        u_physics_hat = pred_physics[:,0:1]
        rho_physics_hat = pred_physics[:,1:2]
        p_physics_hat = pred_physics[:,2:3]
    
        r1_ph, r2_ph, r3_ph = self.solver.compute_damping_first_order_residuals(x_hat=x_physics_hat, t_hat=t_physics_hat, u_hat=u_physics_hat, p_hat=p_physics_hat, rho_hat=rho_physics_hat, plus_attenuation=plus_attenuation)

        return (r1_ph**2).mean(), (r2_ph**2).mean(), (r3_ph**2).mean()

    def compute_linear_second_order_pde_residual(self, pinn, N_sample_pde, x_min, x_max, t_min, t_max):
        x_physics = x_min + (x_max - x_min) * torch.rand(N_sample_pde, 1, device=self.device, requires_grad=True)
        t_physics = t_min + (t_max - t_min) * torch.rand(N_sample_pde, 1, device=self.device, requires_grad=True)

        x_physics_hat, t_physics_hat, _, _, _ = self.solver.scale(x=x_physics, t=t_physics)
        xt_physics_hat = torch.cat([x_physics_hat, t_physics_hat], dim=1)

        pred_physics = pinn(xt_physics_hat)
        p_physics_hat = pred_physics[:,2:3]
    
        r = self.solver.compute_linear_second_order_residuals(x_physics_hat, t_physics_hat, p_physics_hat)

        return (r.to(torch.float64)**2).mean()

    def compute_linear_second_order_pde_residual_biased_sampling(self, pinn, N_sample_pde, x_min, x_max, t_min, t_max, u_power=0.3):
        x_physics = x_min + (x_max - x_min) * torch.rand(N_sample_pde, 1, device=self.device, requires_grad=True)
        
        u = torch.rand(N_sample_pde, 1, device=self.device)
        t_physics = t_min + (t_max - t_min) * u**u_power
        t_physics.requires_grad_(True)

        x_physics_hat, t_physics_hat, _, _, _ = self.solver.scale(x=x_physics, t=t_physics)
        xt_physics_hat = torch.cat([x_physics_hat, t_physics_hat], dim=1)

        pred_physics = pinn(xt_physics_hat)
        p_physics_hat = pred_physics[:,2:3]
    
        r = self.solver.compute_linear_second_order_residuals(x_physics_hat, t_physics_hat, p_physics_hat)

        return (r.to(torch.float64)**2).mean()
    
    def compute_nonlinear_second_order_pde_residual(self, pinn, N_sample_pde, x_min, x_max, t_min, t_max):
        x_physics = x_min + (x_max - x_min) * torch.rand(N_sample_pde, 1, device=self.device, requires_grad=True)
        t_physics = t_min + (t_max - t_min) * torch.rand(N_sample_pde, 1, device=self.device, requires_grad=True)

        x_physics_hat, t_physics_hat, _, _, _ = self.solver.scale(x=x_physics, t=t_physics)
        xt_physics_hat = torch.cat([x_physics_hat, t_physics_hat], dim=1)

        pred_physics = pinn(xt_physics_hat)
        p_physics_hat = pred_physics[:,2:3]
    
        r = self.solver.compute_nonlinear_second_order_residuals(x_physics_hat, t_physics_hat, p_physics_hat)

        return (r.to(torch.float64)**2).mean()

    def compute_nonlinear_undamped_second_order_pde_residual(self, pinn, N_sample_pde, x_min, x_max, t_min, t_max):
        x_physics = x_min + (x_max - x_min) * torch.rand(N_sample_pde, 1, device=self.device, requires_grad=True)
        t_physics = t_min + (t_max - t_min) * torch.rand(N_sample_pde, 1, device=self.device, requires_grad=True)

        x_physics_hat, t_physics_hat, _, _, _ = self.solver.scale(x=x_physics, t=t_physics)
        xt_physics_hat = torch.cat([x_physics_hat, t_physics_hat], dim=1)

        pred_physics = pinn(xt_physics_hat)
        p_physics_hat = pred_physics[:,2:3]
    
        r = self.solver.compute_nonlinear_undamped_second_order_residuals(x_physics_hat, t_physics_hat, p_physics_hat)

        return (r.to(torch.float64)**2).mean()
        
    def compute_nonlinear_second_order_pde_residual_biased_sampling(self, pinn, N_sample_pde, x_min, x_max, t_min, t_max, u_power=0.3):
        x_physics = x_min + (x_max - x_min) * torch.rand(N_sample_pde, 1, device=self.device, requires_grad=True)
        u = torch.rand(N_sample_pde, 1, device=self.device)
        t_physics = t_min + (t_max - t_min) * u**u_power
        t_physics.requires_grad_(True)

        x_physics_hat, t_physics_hat, _, _, _ = self.solver.scale(x=x_physics, t=t_physics)
        xt_physics_hat = torch.cat([x_physics_hat, t_physics_hat], dim=1)

        pred_physics = pinn(xt_physics_hat)
        p_physics_hat = pred_physics[:,2:3]
    
        r = self.solver.compute_nonlinear_second_order_residuals(x_physics_hat, t_physics_hat, p_physics_hat)

        return (r.to(torch.float64)**2).mean()

    def compute_nonlinear_second_order_pde_residual_scaled(self, pinn, N_sample_pde, x_min, x_max, t_min, t_max):
        x_physics = x_min + (x_max - x_min) * torch.rand(N_sample_pde, 1, device=self.device, requires_grad=True)
        t_physics = t_min + (t_max - t_min) * torch.rand(N_sample_pde, 1, device=self.device, requires_grad=True)

        x_physics_hat, t_physics_hat, _, _, _ = self.solver.scale(x=x_physics, t=t_physics)
        xt_physics_hat = torch.cat([x_physics_hat, t_physics_hat], dim=1)

        pred_physics = pinn(xt_physics_hat)
        p_physics_hat = pred_physics[:,2:3]
    
        r_hat = self.solver.compute_nonlinear_second_order_residuals_scaled(x_physics_hat, t_physics_hat, p_physics_hat)

        return (r_hat**2).mean()

    def compute_damping_second_order_pde_residual(self, pinn, N_sample_pde, x_min, x_max, t_min, t_max, plus_attenuation=False):
        x_physics = x_min + (x_max - x_min) * torch.rand(N_sample_pde, 1, device=self.device, requires_grad=True)
        t_physics = t_min + (t_max - t_min) * torch.rand(N_sample_pde, 1, device=self.device, requires_grad=True)

        x_physics_hat, t_physics_hat, _, _, _ = self.solver.scale(x=x_physics, t=t_physics)
        xt_physics_hat = torch.cat([x_physics_hat, t_physics_hat], dim=1)

        pred_physics = pinn(xt_physics_hat)
        p_physics_hat = pred_physics[:,2:3]
    
        r = self.solver.compute_damping_second_order_residuals(x_physics_hat, t_physics_hat, p_physics_hat, plus_attenuation=plus_attenuation)

        return (r.to(torch.float64)**2).mean()

    def compute_damping_second_order_pde_residual_scaled(self, pinn, N_sample_pde, x_min, x_max, t_min, t_max):
        x_physics = x_min + (x_max - x_min) * torch.rand(N_sample_pde, 1, device=self.device, requires_grad=True)
        t_physics = t_min + (t_max - t_min) * torch.rand(N_sample_pde, 1, device=self.device, requires_grad=True)

        x_physics_hat, t_physics_hat, _, _, _ = self.solver.scale(x=x_physics, t=t_physics)
        xt_physics_hat = torch.cat([x_physics_hat, t_physics_hat], dim=1)

        pred_physics = pinn(xt_physics_hat)
        p_physics_hat = pred_physics[:,2:3]
    
        r_hat = self.solver.compute_damping_second_order_residuals_scaled(x_physics_hat, t_physics_hat, p_physics_hat)

        return (r_hat**2).mean()

    def compute_source_pressure_loss(self, pinn, N_sample_src, t_min, t_max): 
        N_gaussian = int(0.1 * N_sample_src)
        N_uniform = N_sample_src - N_gaussian

        t_gaussian = self.params.tc + self.params.sigma_t * torch.randn(N_gaussian, 1, device=self.device)
        t_uniform = self.params.t_end * torch.rand(N_uniform, 1, device=self.device)

        t_src = torch.cat([t_gaussian, t_uniform], dim=0)
        x_src = self.params.x0 * torch.ones(N_sample_src, 1, device=self.device)

        x_src.requires_grad_(True)
        t_src.requires_grad_(True)

        x_src_hat, t_src_hat, _, _, _ = self.solver.scale(x=x_src, t=t_src)
        xt_src_hat = torch.cat([x_src_hat, t_src_hat], dim=1)

        pred_src = pinn(xt_src_hat)
        p_src_hat = pred_src[:, 2:3]

        p_true = self.solver.pressure_source(t_src)

        p_src = p_src_hat * self.solver.p_scale
        MSE_src = torch.mean((p_src - p_true) ** 2)

        return MSE_src

    def compute_source_pressure_loss_hat(self, pinn, N_sample_src):
        N_gaussian = int(0.1 * N_sample_src)
        N_uniform = N_sample_src - N_gaussian

        t_gaussian = self.params.tc + self.params.sigma_t * torch.randn(N_gaussian, 1, device=self.device)
        t_uniform = self.params.t_end * torch.rand(N_uniform, 1, device=self.device)

        t_src = torch.cat([t_gaussian, t_uniform], dim=0)
        x_src = self.params.x0 * torch.ones(N_sample_src, 1, device=self.device)

        x_src.requires_grad_(True)
        t_src.requires_grad_(True)

        x_src_hat, t_src_hat, _, _, _ = self.solver.scale(x=x_src, t=t_src)
        xt_src_hat = torch.cat([x_src_hat, t_src_hat], dim=1)

        pred_src = pinn(xt_src_hat)
        p_src_hat = pred_src[:, 2:3]

        p_true = self.solver.pressure_source(t_src)
        p_true_hat = p_true / self.solver.p_scale

        MSE_src_hat = torch.mean((p_src_hat - p_true_hat) ** 2)

        return MSE_src_hat
    
    # def compute_physical_loss_at_source(self, pinn, N_sample_pde, t_min, t_max): 
    #     x_physics = self.params.x0 * torch.ones(N_sample_pde, 1, device=self.device)
    #     t_physics = t_min + (t_max - t_min) * torch.rand(N_sample_pde, 1, device=self.device)
    #     x_physics.requires_grad_(True)
    #     t_physics.requires_grad_(True)

    #     x_physics_hat, t_physics_hat, _, _, _ = self.solver.scale(x=x_physics, t=t_physics)
    #     xt_physics_hat = torch.cat([x_physics_hat, t_physics_hat], dim=1)

    #     pred_physics = pinn(xt_physics_hat)
    #     u_physics_hat = pred_physics[:,0:1]
    #     rho_physics_hat = pred_physics[:,1:2]
    #     p_physics_hat = pred_physics[:,2:3]
    
    #     r1_ph_src, r2_ph_src, r3_ph_src = self.solver.compute_residuals(x_physics_hat, t_physics_hat, u_physics_hat, p_physics_hat, rho_physics_hat)

    #     return (r1_ph_src**2).mean(), (r2_ph_src**2).mean(), (r3_ph_src**2).mean()

    def compute_linear_second_order_pde_residual_scaled(self, pinn, N_sample_pde, x_min, x_max, t_min, t_max):
        x_physics = x_min + (x_max - x_min) * torch.rand(N_sample_pde, 1, device=self.device, requires_grad=True)
        t_physics = t_min + (t_max - t_min) * torch.rand(N_sample_pde, 1, device=self.device, requires_grad=True)

        x_physics_hat, t_physics_hat, _, _, _ = self.solver.scale(x=x_physics, t=t_physics)
        xt_physics_hat = torch.cat([x_physics_hat, t_physics_hat], dim=1)

        pred_physics = pinn(xt_physics_hat)
        p_physics_hat = pred_physics[:,2:3]
    
        r_hat = self.solver.compute_linear_second_order_residuals_scaled(x_physics_hat, t_physics_hat, p_physics_hat)

        return (r_hat**2).mean()
    
    def compute_linear_second_order_pde_residual_scaled_biased_sampling(self, pinn, N_sample_pde, x_min, x_max, t_min, t_max, u_power=0.3):
        x_physics = x_min + (x_max - x_min) * torch.rand(N_sample_pde, 1, device=self.device, requires_grad=True)
        
        u = torch.rand(N_sample_pde, 1, device=self.device)
        t_physics = t_min + (t_max - t_min) * u**u_power
        t_physics.requires_grad_(True)

        x_physics_hat, t_physics_hat, _, _, _ = self.solver.scale(x=x_physics, t=t_physics)
        xt_physics_hat = torch.cat([x_physics_hat, t_physics_hat], dim=1)

        pred_physics = pinn(xt_physics_hat)
        p_physics_hat = pred_physics[:,2:3]
    
        r_hat = self.solver.compute_linear_second_order_residuals_scaled(x_physics_hat, t_physics_hat, p_physics_hat)

        return (r_hat**2).mean()

    # def compute_linear_second_order_pde_residual_at_source(self, pinn, N_sample_src, t_min, t_max):
    #     t_src = t_min + (t_max - t_min) * torch.rand(N_sample_src, 1, device=self.device, requires_grad=True)
    #     x_src = self.params.x0 * torch.rand(N_sample_src, 1, device=self.device, requires_grad=True)

    #     x_physics_hat, t_physics_hat, _, _, _ = self.solver.scale(x=x_src, t=t_src)
    #     xt_physics_hat = torch.cat([x_physics_hat, t_physics_hat], dim=1)

    #     pred_physics = pinn(xt_physics_hat)
    #     p_physics_hat = pred_physics[:,2:3]
    
    #     r_hat = self.solver.compute_simplified_second_order_residuals_scaled(x_physics_hat, t_physics_hat, p_physics_hat)

    #     return (r_hat**2).mean()

    # def compute_physical_loss_linear_homo_u_p(self, pinn, N_sample_pde, x_min, x_max, t_min, t_max): 
    #     x_physics = x_min + (x_max - x_min) * torch.rand(N_sample_pde, 1, device=self.device)
    #     t_physics = t_min + (t_max - t_min) * torch.rand(N_sample_pde, 1, device=self.device)
    #     x_physics.requires_grad_(True)
    #     t_physics.requires_grad_(True)

    #     x_physics_hat, t_physics_hat, _, _, _ = self.solver.scale(x=x_physics, t=t_physics)
    #     xt_physics_hat = torch.cat([x_physics_hat, t_physics_hat], dim=1)

    #     pred_physics = pinn(xt_physics_hat)
    #     u_physics_hat = pred_physics[:,0:1]
    #     p_physics_hat = pred_physics[:,2:3]
    
    #     r1_ph, r2_ph = self.solver.compute_residuals_linear_homo_u_p_scaled(x_hat=x_physics_hat, t_hat=t_physics_hat, u_hat=u_physics_hat, p_hat=p_physics_hat)

    #     return (r1_ph**2).mean(), (r2_ph**2).mean()

    # def compute_physical_loss_linear_heter(self, pinn, N_sample_pde, x_min, x_max, t_min, t_max): 
    #     x_physics = x_min + (x_max - x_min) * torch.rand(N_sample_pde, 1, device=self.device)
    #     t_physics = t_min + (t_max - t_min) * torch.rand(N_sample_pde, 1, device=self.device)
    #     x_physics.requires_grad_(True)
    #     t_physics.requires_grad_(True)

    #     x_physics_hat, t_physics_hat, _, _, _ = self.solver.scale(x=x_physics, t=t_physics)
    #     xt_physics_hat = torch.cat([x_physics_hat, t_physics_hat], dim=1)

    #     pred_physics = pinn(xt_physics_hat)
    #     u_physics_hat = pred_physics[:,0:1]
    #     rho_physics_hat = pred_physics[:,1:2]
    #     p_physics_hat = pred_physics[:,2:3]
    
    #     r1_ph, r2_ph, r3_ph = self.solver.compute_residuals_linear_heter_scaled(x_physics_hat, t_physics_hat, u_physics_hat, p_physics_hat, rho_physics_hat)

    #     return (r1_ph**2).mean(), (r2_ph**2).mean(), (r3_ph**2).mean()
    
    # def compute_physical_loss_nonlinear_homo_p(self, pinn, N_sample_pde, x_min, x_max, t_min, t_max): 
    #     x_physics = x_min + (x_max - x_min) * torch.rand(N_sample_pde, 1, device=self.device)
    #     t_physics = t_min + (t_max - t_min) * torch.rand(N_sample_pde, 1, device=self.device)
    #     x_physics.requires_grad_(True)
    #     t_physics.requires_grad_(True)

    #     x_physics_hat, t_physics_hat, _, _, _ = self.solver.scale(x=x_physics, t=t_physics)
    #     xt_physics_hat = torch.cat([x_physics_hat, t_physics_hat], dim=1)

    #     pred_physics = pinn(xt_physics_hat)
    #     p_physics_hat = pred_physics[:,2:3]
    
    #     r_ph = self.solver.compute_residuals_nonlinear_p_scaled(x_physics_hat, t_physics_hat, p_physics_hat)

    #     return (r_ph**2).mean()
        
    # def compute_spectral_physical_loss(self, pinn, batch_size):
    #     """
    #     Computes the physical loss using a structured pseudo-spectral grid 
    #     so that the spatial FFT can correctly compute the fractional Laplacian.
    #     """
    #     # 1. Generate the static, ordered spatial grid points in physical units
    #     # Shape: (Nx, 1)
    #     x_grid = np.linspace(0, self.params.x_end, self.params.Nx, endpoint=False).reshape(-1, 1)
        
    #     # 2. Randomly sample a batch of continuous time points (e.g., 32 different snapshots)
    #     # Assuming your solver's sample_batch can give you random time points within [0, T_max]
    #     _, t_samples = self.solver.sample_batch(batch_size, self.device, 1)
    #     t_samples = t_samples.cpu().numpy()  # Extract to numpy for meshgrid
        
    #     # 3. Create a 2D grid structure: every x paired with every sampled t
    #     # X_mesh and T_mesh shapes: (Nx, batch_time_samples)
    #     X_mesh, T_mesh = np.meshgrid(x_grid.flatten(), t_samples.flatten(), indexing='ij')
        
    #     # 4. Flatten out to pass to the neural network but maintain spatial ordering per time column
    #     x_physics = torch.tensor(X_mesh.flatten().reshape(-1, 1), dtype=torch.float32, device=self.device, requires_grad=True)
    #     t_physics = torch.tensor(T_mesh.flatten().reshape(-1, 1), dtype=torch.float32, device=self.device, requires_grad=True)

    #     # 5. Scale to dimensionless network input
    #     x_physics_hat, t_physics_hat, _, _, _ = self.solver.scale(x=x_physics, t=t_physics)
    #     xt_physics_hat = torch.cat([x_physics_hat, t_physics_hat], dim=1)

    #     # 6. Forward pass through PINN -> Outputs shape: (Nx * batch_time_samples, 3)
    #     pred_physics = pinn(xt_physics_hat)
    #     u_physics_hat = pred_physics[:, 0:1]
    #     rho_physics_hat = pred_physics[:, 1:2]
    #     p_physics_hat = pred_physics[:, 2:3]
    
    #     # 7. Compute residuals, explicitly passing the temporal batch size for unflattening
    #     r1_ph, r2_ph, r3_ph = self.solver.compute_residuals_scaled(
    #         x_physics_hat, t_physics_hat, u_physics_hat, p_physics_hat, rho_physics_hat, 
    #         batch_size=batch_size
    #     )

    #     return (r1_ph**2).mean(), (r2_ph**2).mean(), (r3_ph**2).mean()

    # def compute_periodicity_loss(self, pinn, N_sample_period, x_min, x_max, t_min, t_max):
    #     '''compute periodicity loss between two points separated by one wavelength.'''
    #     x_period = x_min + (x_max - x_min) * torch.rand(N_sample_period, 1, device=self.device, requires_grad=True)
    #     t_period = t_min + (t_max - t_min) * torch.rand(N_sample_period, 1, device=self.device, requires_grad=True)
    #     x_next = x_period + self.params.points_per_wavelength * self.params.dx

    #     x_period_hat, t_period_hat, _, _, _ = self.solver.scale(x=x_period, t=t_period)
    #     x_next_hat, t_next_hat, _, _, _ = self.solver.scale(x=x_next, t=t_period)

    #     xt = torch.cat([x_period_hat, t_period_hat], dim=1)
    #     xt_next = torch.cat([x_next_hat, t_next_hat], dim=1)

    #     pred = pinn(xt)
    #     pred_next = pinn(xt_next)

    #     u = pred[:, 0:1]
    #     rho = pred[:, 1:2]
    #     p = pred[:, 2:3]

    #     u_next = pred_next[:, 0:1]
    #     rho_next = pred_next[:, 1:2] 
    #     p_next = pred_next[:, 2:3]

    #     MSE_period_u = ((u-u_next)**2).mean()
    #     MSE_period_rho = ((rho-rho_next)**2).mean()
    #     MSE_period_p = ((p-p_next)**2).mean()

    #     MSE_period = MSE_period_u + MSE_period_rho + MSE_period_p

    #     return MSE_period, MSE_period_u, MSE_period_rho, MSE_period_p

    # def compute_periodicity_loss_between_trained_and_untrained(self, pinn, N_sample_period, x_min, x_max):
    #     '''compute periodicity loss between two points separated by one wavelength.'''
    #     t_min = 8000 * self.params.dt
    #     t_max = 10000 * self.params.dt
    #     x_period = x_min + (x_max - x_min) * torch.rand(N_sample_period, 1, device=self.device, requires_grad=True)
    #     t_period = t_min + (t_max - t_min) * torch.rand(N_sample_period, 1, device=self.device, requires_grad=True)
    #     x_next = x_period + 10 * self.params.points_per_wavelength * self.params.dx

    #     x_period_hat, t_period_hat, _, _, _ = self.solver.scale(x=x_period, t=t_period)
    #     x_next_hat, t_next_hat, _, _, _ = self.solver.scale(x=x_next, t=t_period)

    #     xt = torch.cat([x_period_hat, t_period_hat], dim=1)
    #     xt_next = torch.cat([x_next_hat, t_next_hat], dim=1)

    #     pred = pinn(xt)
    #     pred_next = pinn(xt_next)

    #     u = pred[:, 0:1]
    #     rho = pred[:, 1:2]
    #     p = pred[:, 2:3]

    #     u_next = pred_next[:, 0:1]
    #     rho_next = pred_next[:, 1:2] 
    #     p_next = pred_next[:, 2:3]

    #     MSE_period_u = ((u-u_next)**2).mean()
    #     MSE_period_rho = ((rho-rho_next)**2).mean()
    #     MSE_period_p = ((p-p_next)**2).mean()

    #     MSE_period = MSE_period_u + MSE_period_rho + MSE_period_p

    #     return MSE_period, MSE_period_u, MSE_period_rho, MSE_period_p

    # def compute_num_wavelength_periodicity_loss(self, pinn, N_sample_period, number_of_wavelengths, x_start,t_min, t_max):
    #     '''compute periodicity loss between two points separated by one wavelength.'''
    #     x_period = x_start * torch.rand(N_sample_period, 1, device=self.device, requires_grad=True)
    #     t_period = t_min + (t_max - t_min) * torch.rand(N_sample_period, 1, device=self.device, requires_grad=True)
    #     x_next = x_period + self.params.points_per_wavelength * self.params.dx * number_of_wavelengths

    #     x_period_hat, t_period_hat, _, _, _ = self.solver.scale(x=x_period, t=t_period)
    #     x_next_hat, t_next_hat, _, _, _ = self.solver.scale(x=x_next, t=t_period)

    #     xt = torch.cat([x_period_hat, t_period_hat], dim=1)
    #     xt_next = torch.cat([x_next_hat, t_next_hat], dim=1)

    #     pred = pinn(xt)
    #     pred_next = pinn(xt_next)

    #     u = pred[:, 0:1]
    #     rho = pred[:, 1:2]
    #     p = pred[:, 2:3]

    #     u_next = pred_next[:, 0:1]
    #     rho_next = pred_next[:, 1:2] 
    #     p_next = pred_next[:, 2:3]

    #     MSE_period_u = ((u-u_next)**2).mean()
    #     MSE_period_rho = ((rho-rho_next)**2).mean()
    #     MSE_period_p = ((p-p_next)**2).mean()

    #     MSE_period = MSE_period_u + MSE_period_rho + MSE_period_p

    #     return MSE_period, MSE_period_u, MSE_period_rho, MSE_period_p
    
    # def sample_extrema_points(self, N, x_min, x_max, t_min, t_max):
    #     '''only for linear wave'''
    #     x = x_min + (x_max - x_min) * torch.rand(N, 1, device=self.device)
    #     t = t_min + (t_max - t_min) * torch.rand(N, 1, device=self.device)

    #     n_cont = 2 * self.params.source_freq * (t - (x - self.params.x0)/self.params.c0) - 0.5

    #     n = torch.round(n_cont)

    #     t = (2*n + 1)/(4*self.params.source_freq) + (x - self.params.x0)/self.params.c0

    #     return x, t

    # def compute_periodicity_extrema_loss(self, pinn, N_sample_period, x_min, x_max, t_min, t_max):
    #     '''compute periodicity loss between two extrema points separated by one wavelength'''
    #     x_period, t_period = self.sample_extrema_points(N_sample_period, x_min, x_max, t_min, t_max)
    #     x_next = x_period + self.params.points_per_wavelength * self.params.dx

    #     x_period_hat, t_period_hat, _, _, _ = self.solver.scale(x=x_period, t=t_period)
    #     x_next_hat, t_next_hat, _, _, _ = self.solver.scale(x=x_next, t=t_period)

    #     xt = torch.cat([x_period_hat, t_period_hat], dim=1)
    #     xt_next = torch.cat([x_next_hat, t_next_hat], dim=1)

    #     pred = pinn(xt)
    #     pred_next = pinn(xt_next)

    #     u = pred[:, 0:1]
    #     rho = pred[:, 1:2]
    #     p = pred[:, 2:3]

    #     u_next = pred_next[:, 0:1]
    #     rho_next = pred_next[:, 1:2] 
    #     p_next = pred_next[:, 2:3]

    #     MSE_period_u = ((u-u_next)**2).mean()
    #     MSE_period_rho = ((rho-rho_next)**2).mean()
    #     MSE_period_p = ((p-p_next)**2).mean()

    #     MSE_period = MSE_period_u + MSE_period_rho + MSE_period_p

    #     return MSE_period, MSE_period_u, MSE_period_rho, MSE_period_p

    # def compute_characteristic_loss(self, pinn, N_sample_char, x_min, x_max, t_min, t_max):
    #     x = x_min + (x_max - x_min) * torch.rand(N_sample_char, 1, device=self.device, requires_grad=True)
    #     t = t_min + (t_max - t_min) * torch.rand(N_sample_char, 1, device=self.device, requires_grad=True)

    #     x_next = x + self.params.c0 * self.params.dt
    #     t_next = t + self.params.dt

    #     x_hat, t_hat, _, _, _ = self.solver.scale(x=x, t=t)
    #     x_next_hat, t_next_hat, _, _, _ = self.solver.scale(x=x_next, t=t_next)

    #     xt = torch.cat([x_hat, t_hat], dim=1)
    #     xt_next = torch.cat([x_next_hat, t_next_hat], dim=1)

    #     pred = pinn(xt)
    #     pred_next = pinn(xt_next)

    #     u = pred[:, 0:1]
    #     rho = pred[:, 1:2]
    #     p = pred[:, 2:3]

    #     u_next = pred_next[:, 0:1]
    #     rho_next = pred_next[:, 1:2] 
    #     p_next = pred_next[:, 2:3]

    #     MSE_char_u = ((u-u_next)**2).mean()
    #     MSE_char_rho = ((rho-rho_next)**2).mean()
    #     MSE_char_p = ((p-p_next)**2).mean()

    #     MSE_char = MSE_char_u + MSE_char_rho + MSE_char_p

    #     return MSE_char, MSE_char_u, MSE_char_rho, MSE_char_p

    # def compute_r1(self, pinn, N_sample_pde, x_min, x_max, t_min, t_max): 
    #     x_physics = x_min + (x_max - x_min) * torch.rand(N_sample_pde, 1, device=self.device, requires_grad=True)
    #     t_physics = t_min + (t_max - t_min) * torch.rand(N_sample_pde, 1, device=self.device, requires_grad=True)

    #     x_physics_hat, t_physics_hat, _, _, _ = self.solver.scale(x=x_physics, t=t_physics)
    #     xt_physics_hat = torch.cat([x_physics_hat, t_physics_hat], dim=1)

    #     pred_physics = pinn(xt_physics_hat)
    #     u_physics_hat = pred_physics[:,0:1]
    #     rho_physics_hat = pred_physics[:,1:2]
    #     p_physics_hat = pred_physics[:,2:3]
    
    #     r1 = self.solver.compute_r1_scaled(x_physics_hat, t_physics_hat, u_physics_hat, p_physics_hat, rho_physics_hat)

    #     return r1

    # def compute_r2(self, pinn, N_sample_pde, x_min, x_max, t_min, t_max): 
    #     x_physics = x_min + (x_max - x_min) * torch.rand(N_sample_pde, 1, device=self.device, requires_grad=True)
    #     t_physics = t_min + (t_max - t_min) * torch.rand(N_sample_pde, 1, device=self.device, requires_grad=True)

    #     x_physics_hat, t_physics_hat, _, _, _ = self.solver.scale(x=x_physics, t=t_physics)
    #     xt_physics_hat = torch.cat([x_physics_hat, t_physics_hat], dim=1)

    #     pred_physics = pinn(xt_physics_hat)
    #     u_physics_hat = pred_physics[:,0:1]
    #     rho_physics_hat = pred_physics[:,1:2]
    #     p_physics_hat = pred_physics[:,2:3]
    
    #     r2 = self.solver.compute_r2_scaled(x_physics_hat, t_physics_hat, u_physics_hat, p_physics_hat, rho_physics_hat)

    #     return r2

    # def compute_r3(self, pinn, N_sample_pde, x_min, x_max, t_min, t_max): 
    #     x_physics = x_min + (x_max - x_min) * torch.rand(N_sample_pde, 1, device=self.device, requires_grad=True)
    #     t_physics = t_min + (t_max - t_min) * torch.rand(N_sample_pde, 1, device=self.device, requires_grad=True)

    #     x_physics_hat, t_physics_hat, _, _, _ = self.solver.scale(x=x_physics, t=t_physics)
    #     xt_physics_hat = torch.cat([x_physics_hat, t_physics_hat], dim=1)

    #     pred_physics = pinn(xt_physics_hat)
    #     u_physics_hat = pred_physics[:,0:1]
    #     rho_physics_hat = pred_physics[:,1:2]
    #     p_physics_hat = pred_physics[:,2:3]
    
    #     r3 = self.solver.compute_r3_scaled(x_physics_hat, t_physics_hat, u_physics_hat, p_physics_hat, rho_physics_hat)

    #     return r3
      
    # def compute_source_sample_loss(self, pinn, N_sample_src, t_min, t_max): 
    #     t_src = t_min + (t_max - t_min) * torch.rand(N_sample_src, 1, device=self.device, requires_grad=True)
    #     x_src = torch.full_like(t_src, self.params.x0)

    #     x_src.requires_grad_(True)
    #     t_src.requires_grad_(True)

    #     x_src_hat, t_src_hat, _, _, _ = self.solver.scale(x=x_src, t=t_src)
    #     xt_src_hat = torch.cat([x_src_hat, t_src_hat], dim=1)

    #     pred_src = pinn(xt_src_hat)
    #     u_src_hat = pred_src[:, 0:1]
    #     rho_src_hat = pred_src[:, 1:2]
    #     p_src_hat = pred_src[:, 2:3]

    #     r1_src, r2_src, r3_src = self.solver.compute_residuals_scaled(x_src_hat, t_src_hat, u_src_hat, rho_src_hat, p_src_hat)

    #     return (r1_src**2).mean(), (r2_src**2).mean(), (r3_src**2).mean()
    
    # def compute_single_second_order_pde_residual_on_average(
    #     self, pinn, N_x, N_t, x_min, x_max, t_min, t_max
    # ):
    #     x = torch.linspace(x_min, x_max, N_x, device=self.device)
    #     t = torch.linspace(t_min, t_max, N_t, device=self.device)

    #     X, T = torch.meshgrid(x, t, indexing='ij')

    #     x_physics = X.reshape(-1, 1).requires_grad_(True)
    #     t_physics = T.reshape(-1, 1).requires_grad_(True)

    #     x_hat, t_hat, _, _, _ = self.solver.scale(x=x_physics, t=t_physics)
    #     xt_hat = torch.cat([x_hat, t_hat], dim=1)

    #     pred = pinn(xt_hat)
    #     p_hat = pred[:, 2:3]

    #     r = self.solver.compute_simplified_second_order_residuals_scaled(
    #         x_hat, t_hat, p_hat
    #     )
    #     print(f"Average second-order residual: {r.mean().item():.4e}")
    #     return (r ** 2).mean()
    
    def print_loss(self, i, start_time, end_time, loss, loss_u, loss_rho, loss_p, mse_r1, mse_r2, mse_r3, MSE_src, mse_r1_src, mse_r2_src, mse_r3_src): 
        print(
            f"Step {i:5d} | "
            f"Accumulated time used {end_time - start_time:.2f} seconds \n"
            f"Total Loss {loss.item():.4e} \n"
            f"Loss on u {loss_u.item():.4e} | "
            f"Loss on rho {loss_rho.item():.4e} | "
            f"Loss on p {loss_p.item():.4e} \n"
            f"MSE r1 {mse_r1.mean().item():.4e} | "
            f"MSE r2 {mse_r2.mean().item():.4e} | "
            f"MSE r3 {mse_r3.mean().item():.4e} \n"
            f"Loss on src {MSE_src.item():.4e} \n"
            f"MSE r1_src {mse_r1_src.mean().item():.4e} | "
            f"MSE r2_src {mse_r2_src.mean().item():.4e} | "
            f"MSE r3_src {mse_r3_src.mean().item():.4e}"
        )

    def plot_loss_epoch(self, mse_s, mse_r1, mse_r2, mse_r3, mse_r1_src, mse_r2_src, mse_r3_src, i=None, axvline=False, save_path=None):
        mse_r1 = np.array(mse_r1)
        mse_r2 = np.array(mse_r2)
        mse_r3 = np.array(mse_r3)
        mse_r1_src = np.array(mse_r1_src)
        mse_r2_src = np.array(mse_r2_src)
        mse_r3_src = np.array(mse_r3_src)

        mse_pde = mse_r1 + mse_r2 + mse_r3
        mse_pde_src = mse_r1_src + mse_r2_src + mse_r3_src

        alpha= 0.7

        fig, axes = plt.subplots(3, 1, figsize=(8, 9))

        axes[0].plot(mse_pde, label="MSE_r", color='blue', alpha=alpha-0.1)
        axes[0].plot(mse_s, label="MSE_S", color='red', alpha=alpha)
        axes[0].plot(mse_pde_src, label="MSE_r_src", color='orange', alpha=alpha)

        axes[1].plot(mse_r2, label="MSE_r2", color='blue', alpha=alpha-0.1)
        axes[1].plot(mse_r3, label="MSE_r3", color='orange', alpha=alpha)
        axes[1].plot(mse_r1, label="MSE_r1", color='red', alpha=alpha)

        axes[2].plot(mse_r3_src, label="MSE_r3_src", color='orange', alpha=alpha)
        axes[2].plot(mse_r1_src, label="MSE_r1_src", color='red', alpha=alpha)
        axes[2].plot(mse_r2_src, label="MSE_r2_src", color='blue', alpha=alpha-0.1)

        for ax in axes:
            ax.set_yscale("log")
            ax.set_ylabel("Loss")
            ax.legend()

        axes[-1].set_xlabel("Epoch")

        if axvline:
            for ax in axes:
                ax.axvline(x=int(i/2), linestyle="--", linewidth=2)

        plt.tight_layout()

        if save_path is not None:
            plt.savefig(save_path, dpi=300)
            print("Successfully saved plot at ", save_path)
        else:
            plt.show()

        plt.close()

    def plot_full_loss_epoch(self, loss_1, loss_2, loss_3, loss_4, loss_5, save=False, save_path=None):
        plt.figure(figsize=(8,5))

        plt.plot(loss_1, label="MSE_S", color='black')
        plt.plot(loss_2, label="MSE_r1", color='blue')
        plt.plot(loss_3, label="MSE_r2", color='red')
        plt.plot(loss_4, label="MSE_r3", color='yellow')
        plt.plot(loss_5, label="MSE_src", color='grey')

        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.yscale("log")
        plt.legend()
        plt.tight_layout()

        if save:
            plt.savefig(save_path, dpi=300)
        else:
            plt.show()
        
        plt.close()

    # def plot_loss_checkpoint(self, start_point=20000, end_point=40000, save=False):
    #     _, _, i, mse_s_history, mse_pde_history, mse_pde_src_history, r1_ph_history, r2_ph_history, r3_ph_history, r1_src_history, r2_src_history, r3_src_history = self.load_pinn(start_point=start_point, end_point=end_point)
    #     print(f"Loading checkpoint at step {i} successfully.")
    #     self.plot_loss_epoch(mse_s_history, mse_pde_history, mse_pde_src_history, i, save=save, label='MSE') 
    #     self.plot_loss_epoch(r1_ph_history, r2_ph_history, r3_ph_history, i, save=save, label='physical_loss') 
    #     self.plot_loss_epoch(r1_src_history, r2_src_history, r3_src_history, i, save=save, label='physical_loss_src') 

    def calculate_residuals_at_x(self, pinn, N_t, x_value): 
        '''calculate the full time residuals at a specific spatial point.
        N_t: number of time discretisation points for calculate residuals (not for k-wave).'''
        if x_value is None: 
            x_value = self.params.x_detector

        '''compute MSE_PDE'''
        x_physics = torch.full((N_t, 1), x_value, device=self.device, requires_grad=True)
        t_physics = torch.linspace(0.0, self.params.t_end, N_t, device=self.device).unsqueeze(1)
        x_physics.requires_grad_(True)
        t_physics.requires_grad_(True)

        x_physics_hat, t_physics_hat, _, _, _ = self.solver.scale(x=x_physics, t=t_physics)
        xt_physics_hat = torch.cat([x_physics_hat, t_physics_hat], dim=1)

        pred_physics = pinn(xt_physics_hat)
        u_physics_hat = pred_physics[:,0:1]
        rho_physics_hat = pred_physics[:,1:2]
        p_physics_hat = pred_physics[:,2:3]

        r1_ph, r2_ph, r3_ph = self.solver.compute_residuals_scaled(x_physics_hat, t_physics_hat, u_physics_hat, p_physics_hat, rho_physics_hat)
        mse_r1 = r1_ph**2
        mse_r2 = r2_ph**2
        mse_r3 = r3_ph**2

        print(f"Autograd at x_pos {x_value} | MSE of residuals: r1 {mse_r1.mean().item():.4e}, r2 {mse_r2.mean().item():.4e}, r3 {mse_r3.mean().item():.4e}")

        return r1_ph, r2_ph, r3_ph, t_physics, mse_r1, mse_r2, mse_r3
    
    def calculate_residuals(self, pinn): 
        '''compute MSE_PDE'''
        x_physics = torch.linspace(0.0, self.params.x_end, self.params.Nx, device=self.device).detach()
        t_physics = torch.linspace(0.0, self.params.t_end, self.params.Nt, device=self.device).detach()
        
        X, T = torch.meshgrid(x_physics, t_physics, indexing='ij')

        x_flat = X.reshape(-1, 1).requires_grad_(True)
        t_flat = T.reshape(-1, 1).requires_grad_(True)

        x_hat, t_hat, _, _, _ = self.solver.scale(x=x_flat, t=t_flat)
        xt_hat = torch.cat([x_hat, t_hat], dim=1)

        pred_physics = pinn(xt_hat)
        u_physics_hat = pred_physics[:,0:1]
        rho_physics_hat = pred_physics[:,1:2]
        p_physics_hat = pred_physics[:,2:3]

        r1_ph, r2_ph, r3_ph = self.solver.compute_residuals_scaled(x_hat, t_hat, u_physics_hat, p_physics_hat, rho_physics_hat)
        
        r1_plot = r1_ph.reshape(self.params.Nx, self.params.Nt)
        r2_plot = r2_ph.reshape(self.params.Nx, self.params.Nt)
        r3_plot = r3_ph.reshape(self.params.Nx, self.params.Nt)
                             
        # print(f"Mean residuals: r1 {r1.abs().mean().item():.4e}, "
        #             f"r2 {r2.abs().mean().item():.4e}, "
        #             f"r3 {r3.abs().mean().item():.4e}")
        
        return r1_plot, r2_plot, r3_plot
        # return None, None, None
    
    def plot_residuals(self, r1, r2, r3):
        x = torch.linspace(0.0, self.params.x_end, self.params.Nx, device=self.device)
        t = torch.linspace(0.0, self.params.t_end, self.params.Nt, device=self.device)

        X, T = torch.meshgrid(x, t, indexing='ij')

        X_flat = X.reshape(-1, 1)
        T_flat = T.reshape(-1, 1)

        X_flat.requires_grad_(True)
        T_flat.requires_grad_(True)

        r1 = r1.detach().cpu().numpy().reshape(self.params.Nx, self.params.Nt)
        r2 = r2.detach().cpu().numpy().reshape(self.params.Nx, self.params.Nt)
        r3 = r3.detach().cpu().numpy().reshape(self.params.Nx, self.params.Nt)

        X_np = X.detach().cpu().numpy()
        T_np = T.detach().cpu().numpy()

        return r1, r2, r3, X_np, T_np
    
    def calculate_residuals_FD(self, pinn, N_x, N_t, x_value=None): 
        '''
        calculate the residuals using finite difference method at a specific spatial point.
        N_x: number of spatial discretisation points for FD (not for k-wave). 
        N_t: number of time discretisation points for FD (not for k-wave).
        '''
        if x_value is None: 
            x_value = self.params.x_detector

        assert hx <= x_value < self.params.x_end

        ht = self.params.t_end / (N_t - 1)
        hx = self.params.x_end / (N_x - 1)

        '''compute MSE_PDE'''
        x_center = x_value
        x_backward = x_value - hx
        x_forward  = x_value + hx

        x_physics = torch.full((N_t,1), x_center, device=self.device, requires_grad=True)
        x_physics_backward = torch.full((N_t,1), x_backward, device=self.device, requires_grad=True)
        x_physics_forward  = torch.full((N_t,1), x_forward, device=self.device, requires_grad=True)
        
        t_physics = torch.linspace(0.0, self.params.t_end, N_t, device=self.device).unsqueeze(1)

        u_c, rho_c, p_c = self.eval_model(x_physics, t_physics, pinn)
        u_b, _, p_b = self.eval_model(x_physics_backward, t_physics, pinn)
        u_f, _, p_f = self.eval_model(x_physics_forward, t_physics, pinn)

        '''time derivatives'''
        dudt = torch.zeros_like(u_c)
        drhodt = torch.zeros_like(rho_c)
        dudt[1:-1] = (u_c[2:] - u_c[:-2]) / (2*ht)
        drhodt[1:-1] = (rho_c[2:] - rho_c[:-2]) / (2*ht)

        '''boundary for time derivatives'''
        dudt[0]  = (u_c[1] - u_c[0]) / ht
        dudt[-1] = (u_c[-1] - u_c[-2]) / ht

        drhodt[0]  = (rho_c[1] - rho_c[0]) / ht
        drhodt[-1] = (rho_c[-1] - rho_c[-2]) / ht

        '''spatial derivatives'''
        div_p = (p_f - p_b) / (2*hx)
        div_u = (u_f - u_b) / (2*hx)

        '''source'''
        SM_val = self.solver.S_M(x_physics, t_physics).squeeze()

        '''residuals'''
        r1 = dudt + (1.0/self.params.rho0) * div_p
        r2 = drhodt + self.params.rho0 * div_u - SM_val
        r3 = p_c - self.params.c0**2 * rho_c

        return r1, r2, r3
    
    def calculate_residuals_FD_kwave(self, x_point=None):
        if x_point is None: 
            x_point = self.params.detector_pos
        
        ht = self.params.dt
        hx = self.params.dx

        '''compute residuals'''
        u_c = torch.tensor(self.solver.u_fd[x_point, :], dtype=torch.float32, device=self.device)
        rho_c = torch.tensor(self.solver.rho_fd[x_point, :], dtype=torch.float32, device=self.device)
        p_c = torch.tensor(self.solver.p_fd[x_point, :], dtype=torch.float32, device=self.device)

        u_b = torch.tensor(self.solver.u_fd[x_point-1, :], dtype=torch.float32, device=self.device)
        u_f = torch.tensor(self.solver.u_fd[x_point+1, :], dtype=torch.float32, device=self.device)
        p_b = torch.tensor(self.solver.p_fd[x_point-1, :], dtype=torch.float32, device=self.device)
        p_f = torch.tensor(self.solver.p_fd[x_point+1, :], dtype=torch.float32, device=self.device)

        '''time derivatives'''
        dudt = torch.zeros_like(u_c)
        drhodt = torch.zeros_like(rho_c)
        dudt[1:-1] = (u_c[2:] - u_c[:-2]) / (2*ht)
        drhodt[1:-1] = (rho_c[2:] - rho_c[:-2]) / (2*ht)

        '''boundary for time derivatives'''
        dudt[0]  = (u_c[1] - u_c[0]) / ht
        dudt[-1] = (u_c[-1] - u_c[-2]) / ht

        drhodt[0]  = (rho_c[1] - rho_c[0]) / ht
        drhodt[-1] = (rho_c[-1] - rho_c[-2]) / ht

        '''spatial derivatives'''
        div_p = (p_f - p_b) / (2*hx)
        div_u = (u_f - u_b) / (2*hx)

        t = torch.arange(u_c.shape[0]) * ht
        if x_point == self.params.source_pos: 
            SM_val = (2 / (self.params.c0 * self.params.dx)) * \
             self.params.p0 * \
             torch.sin(2 * np.pi * self.params.source_freq * t)
            print(f"Source term detected")
        else:
            SM_val = torch.zeros_like(u_c)

        '''residuals'''
        r1 = dudt + (1.0/self.params.rho0) * div_p
        r2 = drhodt + self.params.rho0 * div_u - SM_val
        r3 = p_c - self.params.c0**2 * rho_c

        mse_r1 = r1**2
        mse_r2 = r2**2
        mse_r3 = r3**2

        print(f"FD-kWave at x_pos {x_point} | MSE of residuals: r1 {(mse_r1.mean().item()):.4e}, r2 {(mse_r2.mean().item()):.4e}, r3 {(mse_r3.mean().item()):.4e}")

        return r1, r2, r3, mse_r1, mse_r2, mse_r3
    
    def calculate_residuals_FD_kwave_random(self, N_sample, x_min, x_max, t_min, t_max):
        ht = self.params.dt
        hx = self.params.dx

        x_idx = torch.randint(x_min, x_max, (N_sample,), device=self.device)
        t_idx = torch.randint(t_min, t_max, (N_sample,), device=self.device)

        u_fd = torch.tensor(self.solver.u_fd, dtype=torch.float32, device=self.device)
        rho_fd = torch.tensor(self.solver.rho_fd, dtype=torch.float32, device=self.device)
        p_fd = torch.tensor(self.solver.p_fd, dtype=torch.float32, device=self.device)

        '''spatial neighbors'''
        u_c = u_fd[x_idx, t_idx]
        rho_c = rho_fd[x_idx, t_idx]
        p_c = p_fd[x_idx, t_idx]

        u_b = u_fd[x_idx - 1, t_idx]
        u_f = u_fd[x_idx + 1, t_idx]

        p_b = p_fd[x_idx - 1, t_idx]
        p_f = p_fd[x_idx + 1, t_idx]

        '''time neighbors'''
        u_t_b = u_fd[x_idx, t_idx - 1]
        u_t_f = u_fd[x_idx, t_idx + 1]

        rho_t_b = rho_fd[x_idx, t_idx - 1]
        rho_t_f = rho_fd[x_idx, t_idx + 1]

        '''derivatives'''
        dudt = (u_t_f - u_t_b) / (2 * ht)
        drhodt = (rho_t_f - rho_t_b) / (2 * ht)

        div_p = (p_f - p_b) / (2 * hx)
        div_u = (u_f - u_b) / (2 * hx)

        '''residuals'''
        r1 = dudt + (1.0 / self.params.rho0) * div_p
        r2 = drhodt + self.params.rho0 * div_u 
        r3 = p_c - self.params.c0**2 * rho_c

        mse_r1 = r1**2
        mse_r2 = r2**2
        mse_r3 = r3**2

        print(
            f"Random FD-kWave residuals | "
            f"r1 {mse_r1.mean().item():.4e}, "
            f"r2 {mse_r2.mean().item():.4e}, "
            f"r3 {mse_r3.mean().item():.4e}"
        )

        return r1, r2, r3, mse_r1, mse_r2, mse_r3

    def calculate_single_residual_FD_kwave_random(self, N_sample, x_min, x_max, t_min, t_max):
        ht = self.params.dt
        hx = self.params.dx

        x_idx = torch.randint(x_min, x_max, (N_sample,), device=self.device)
        t_idx = torch.randint(t_min, t_max, (N_sample,), device=self.device)

        p_fd = torch.tensor(self.solver.p_fd, dtype=torch.float32, device=self.device)

        '''spatial neighbors'''
        p_c = p_fd[x_idx, t_idx]
        p_b = p_fd[x_idx - 1, t_idx]
        p_f = p_fd[x_idx + 1, t_idx]

        '''time neighbors'''
        p_t_b = p_fd[x_idx, t_idx - 1]
        p_t_f = p_fd[x_idx, t_idx + 1]

        '''derivatives'''
        d2p_dx2 = (p_f - 2 * p_c + p_b) / (hx**2)
        d2p_dt2 = (p_t_f - 2 * p_c + p_t_b) / (ht**2)

        '''residual'''
        r = d2p_dt2 - (self.params.c0**2) * d2p_dx2

        mse_r = r**2

        print(
            f"Random FD-kWave residuals | "
            f"r {mse_r.mean().item():.4e}"
        )

        return r, mse_r

    def eval_model(self, x, t, pinn):
        x_hat, t_hat, _, _, _ = self.solver.scale(x=x, t=t)
        xt_hat = torch.cat([x_hat, t_hat], dim=1)
        pred = pinn(xt_hat)

        u_hat = pred[:,0:1]
        rho_hat = pred[:,1:2]
        p_hat = pred[:,2:3]

        x,t,u,rho,p = self.solver.rescale(
            x_hat=x_hat, t_hat=t_hat,
            u_hat=u_hat, rho_hat=rho_hat, p_hat=p_hat
        )
        return u.squeeze(), rho.squeeze(), p.squeeze()

    def plot_residuals_at_x(self, i, r1_ph, r2_ph, r3_ph, t_physics, x_point, y_limit=None, save_path=None): 
        t_plot = t_physics.detach().cpu().numpy().flatten()
        r1_plot = r1_ph.detach().cpu().numpy().flatten()
        r2_plot = r2_ph.detach().cpu().numpy().flatten()
        r3_plot = r3_ph.detach().cpu().numpy().flatten()

        fig, axes = plt.subplots(3, 1, figsize=(8, 8), sharex=True, sharey=True)

        # ---- r1 ----
        axes[0].plot(t_plot, r1_plot)
        axes[0].set_ylabel("r1")
        axes[0].set_title(f"Residuals vs time at x = {x_point}, Step {i}")

        # ---- r2 ----
        axes[1].plot(t_plot, r2_plot)
        axes[1].set_ylabel("r2")

        # ---- r3 ----
        axes[2].plot(t_plot, r3_plot)
        axes[2].set_ylabel("r3")
        axes[2].set_xlabel("t")

        if y_limit is not None:
            for ax in axes:
                ax.set_ylim([-y_limit, y_limit])

        plt.tight_layout()

        if save_path is not None: 
            plt.savefig(save_path, dpi=300)
        else: 
            plt.show()

        plt.close(fig)
    
    def plot_mse_at_x(self, i, r1_ph, r2_ph, r3_ph, t_physics, x_point, y_limit=None, save_path=None): 
        r1_mse = (r1_ph**2).mean(dim=1)
        r2_mse = (r2_ph**2).mean(dim=1)
        r3_mse = (r3_ph**2).mean(dim=1)

        t_plot = t_physics.detach().cpu().numpy().flatten()
        r1_plot = r1_mse.detach().cpu().numpy().flatten()
        r2_plot = r2_mse.detach().cpu().numpy().flatten()
        r3_plot = r3_mse.detach().cpu().numpy().flatten()

        fig, axes = plt.subplots(3, 1, figsize=(8, 8), sharex=True, sharey=True)

        # ---- r1 ----
        axes[0].plot(t_plot, r1_plot)
        axes[0].set_ylabel("r1")
        axes[0].set_title(f"MSE of Residuals vs time at x = {x_point}, Step {i}")

        # ---- r2 ----
        axes[1].plot(t_plot, r2_plot)
        axes[1].set_ylabel("r2")

        # ---- r3 ----
        axes[2].plot(t_plot, r3_plot)
        axes[2].set_ylabel("r3")
        axes[2].set_xlabel("t")

        if y_limit is not None:
            for ax in axes:
                ax.set_ylim([-y_limit, y_limit])

        plt.tight_layout()

        if save_path is not None: 
            plt.savefig(save_path, dpi=300)
        else: 
            plt.show()

        plt.close(fig)
    
    def compare_two_residuals_at_x(self, i, r1_auto_pinn, r2_auto_pinn, r3_auto_pinn, r1_fd_pinn, r2_fd_pinn, r3_fd_pinn, t_physics, x_point, model='FFE', save=False): 
        t_plot = t_physics.detach().cpu().numpy().flatten()
        r1_auto = r1_auto_pinn.detach().cpu().numpy().flatten()
        r2_auto = r2_auto_pinn.detach().cpu().numpy().flatten()
        r3_auto = r3_auto_pinn.detach().cpu().numpy().flatten()
        r1_fd = r1_fd_pinn.detach().cpu().numpy().flatten()
        r2_fd = r2_fd_pinn.detach().cpu().numpy().flatten()
        r3_fd = r3_fd_pinn.detach().cpu().numpy().flatten()

        fig, axes = plt.subplots(3, 1, figsize=(8, 8), sharex=True)

        # ---- r1 ----
        axes[0].plot(t_plot, r1_auto, color='red', label='Autograd from PINN results')
        axes[0].plot(t_plot, r1_fd, color='blue', linestyle='--', label='FD from K-Wave results')
        axes
        axes[0].set_ylabel("r1")
        axes[0].set_title(f"Residuals vs time at x coordinate {x_point}, Step {i}")

        # ---- r2 ----
        axes[1].plot(t_plot, r2_auto, color='red', label='Autograd')
        axes[1].plot(t_plot, r2_fd, color='blue', linestyle='--', label='FD')
        axes[1].set_ylabel("r2")

        # ---- r3 ----
        axes[2].plot(t_plot, r3_auto, color='red', label='Autograd')
        axes[2].plot(t_plot, r3_fd, color='blue', linestyle='--', label='FD')
        axes[2].set_ylabel("r3")
        axes[2].set_xlabel("t")

        axes[0].legend()
        plt.tight_layout()

        if save: 
            plt.savefig(f"figures/1d_linear_homo/compare_FD_autograd/{model}/compare_two_residuals_x_{x_point}.png", dpi=300)
        else: 
            plt.show()
        
        plt.close(fig)
    
    def compare_two_residuals_at_x(self, i, r1_auto_pinn, r2_auto_pinn, r3_auto_pinn, r1_fd_pinn, r2_fd_pinn, r3_fd_pinn, t_physics, x_point, model='FFE', save=False): 
        t_plot = t_physics.detach().cpu().numpy().flatten()
        r1_auto = r1_auto_pinn.detach().cpu().numpy().flatten()
        r2_auto = r2_auto_pinn.detach().cpu().numpy().flatten()
        r3_auto = r3_auto_pinn.detach().cpu().numpy().flatten()
        r1_fd = r1_fd_pinn.detach().cpu().numpy().flatten()
        r2_fd = r2_fd_pinn.detach().cpu().numpy().flatten()
        r3_fd = r3_fd_pinn.detach().cpu().numpy().flatten()

        fig, axes = plt.subplots(3, 1, figsize=(8, 8), sharex=True)

        # ---- r1 ----
        axes[0].plot(t_plot, r1_auto, color='red', label='Autograd from PINN results')
        axes[0].plot(t_plot, r1_fd, color='blue', linestyle='--', label='FD from K-Wave results')
        axes
        axes[0].set_ylabel("r1")
        axes[0].set_title(f"Residuals vs time at x coordinate {x_point}, Step {i}")

        # ---- r2 ----
        axes[1].plot(t_plot, r2_auto, color='red', label='Autograd')
        axes[1].plot(t_plot, r2_fd, color='blue', linestyle='--', label='FD')
        axes[1].set_ylabel("r2")

        # ---- r3 ----
        axes[2].plot(t_plot, r3_auto, color='red', label='Autograd')
        axes[2].plot(t_plot, r3_fd, color='blue', linestyle='--', label='FD')
        axes[2].set_ylabel("r3")
        axes[2].set_xlabel("t")

        axes[0].legend()
        plt.tight_layout()

        if save: 
            plt.savefig(f"figures/1d_linear_homo/compare_FD_autograd/{model}/compare_two_residuals_x_{x_point}.png", dpi=300)
        else: 
            plt.show()
        
        plt.close(fig)
    
    def compare_two_residuals_at_x(self, i, r1_auto_pinn, r2_auto_pinn, r3_auto_pinn, r1_fd_pinn, r2_fd_pinn, r3_fd_pinn, t_physics, x_point, model='FFE', save=False): 
        t_plot = t_physics.detach().cpu().numpy().flatten()
        r1_auto = r1_auto_pinn.detach().cpu().numpy().flatten()
        r2_auto = r2_auto_pinn.detach().cpu().numpy().flatten()
        r3_auto = r3_auto_pinn.detach().cpu().numpy().flatten()
        r1_fd = r1_fd_pinn.detach().cpu().numpy().flatten()
        r2_fd = r2_fd_pinn.detach().cpu().numpy().flatten()
        r3_fd = r3_fd_pinn.detach().cpu().numpy().flatten()

        fig, axes = plt.subplots(3, 1, figsize=(8, 8), sharex=True)

        # ---- r1 ----
        axes[0].plot(t_plot, r1_auto, color='red', label='Autograd from PINN results')
        axes[0].plot(t_plot, r1_fd, color='blue', linestyle='--', label='FD from K-Wave results')
        axes
        axes[0].set_ylabel("r1")
        axes[0].set_title(f"Residuals vs time at x coordinate {x_point}, Step {i}")

        # ---- r2 ----
        axes[1].plot(t_plot, r2_auto, color='red', label='Autograd')
        axes[1].plot(t_plot, r2_fd, color='blue', linestyle='--', label='FD')
        axes[1].set_ylabel("r2")

        # ---- r3 ----
        axes[2].plot(t_plot, r3_auto, color='red', label='Autograd')
        axes[2].plot(t_plot, r3_fd, color='blue', linestyle='--', label='FD')
        axes[2].set_ylabel("r3")
        axes[2].set_xlabel("t")

        axes[0].legend()
        plt.tight_layout()

        if save: 
            plt.savefig(f"figures/1d_linear_homo/compare_FD_autograd/{model}/compare_two_residuals_x_{x_point}.png", dpi=300)
        else: 
            plt.show()
        
        plt.close(fig)

    def compare_two_mse_at_x(self, i, mse_r1_auto_pinn, mse_r2_auto_pinn, mse_r3_auto_pinn, mse_r1_fd_kwave, mse_r2_fd_kwave, mse_r3_fd_kwave, t_physics, x_point, model='FFE', save=False): 
            t_plot = t_physics.detach().cpu().numpy().flatten()
            mse_r1_auto = mse_r1_auto_pinn.detach().cpu().numpy().flatten()
            mse_r2_auto = mse_r2_auto_pinn.detach().cpu().numpy().flatten()
            mse_r3_auto = mse_r3_auto_pinn.detach().cpu().numpy().flatten()
            mse_r1_fd = mse_r1_fd_kwave.detach().cpu().numpy().flatten()
            mse_r2_fd = mse_r2_fd_kwave.detach().cpu().numpy().flatten()
            mse_r3_fd = mse_r3_fd_kwave.detach().cpu().numpy().flatten()

            fig, axes = plt.subplots(3, 1, figsize=(8, 8), sharex=True)

            # ---- r1 ----
            axes[0].plot(t_plot, mse_r1_auto, color='red', label='Autograd from PINN results')
            axes[0].plot(t_plot, mse_r1_fd, color='blue', linestyle='--', label='FD from K-Wave results')
            axes
            axes[0].set_ylabel("r1")
            axes[0].set_title(f"Residuals vs time at x coordinate {x_point}, Step {i}")

            # ---- r2 ----
            axes[1].plot(t_plot, mse_r2_auto, color='red', label='Autograd')
            axes[1].plot(t_plot, mse_r2_fd, color='blue', linestyle='--', label='FD')
            axes[1].set_ylabel("r2")

            # ---- r3 ----
            axes[2].plot(t_plot, mse_r3_auto, color='red', label='Autograd')
            axes[2].plot(t_plot, mse_r3_fd, color='blue', linestyle='--', label='FD')
            axes[2].set_ylabel("r3")
            axes[2].set_xlabel("t")

            axes[0].legend()
            plt.tight_layout()

            if save: 
                plt.savefig(f"figures/1d_linear_homo/compare_FD_autograd/{model}/compare_two_mse_x_{x_point}.png", dpi=300)
            else: 
                plt.show()
            
            plt.close(fig)
    
    def compare_three_residuals_at_x(self, i, r1_auto_pinn, r2_auto_pinn, r3_auto_pinn, r1_fd_pinn, r2_fd_pinn, r3_fd_pinn, r1_fd_kwave, r2_fd_kwave, r3_fd_kwave, t_physics, x_point, model='FFE', save=False): 
        t_plot = t_physics.detach().cpu().numpy().flatten()
        r1_auto = r1_auto_pinn.detach().cpu().numpy().flatten()
        r2_auto = r2_auto_pinn.detach().cpu().numpy().flatten()
        r3_auto = r3_auto_pinn.detach().cpu().numpy().flatten()
        r1_fd = r1_fd_pinn.detach().cpu().numpy().flatten()
        r2_fd = r2_fd_pinn.detach().cpu().numpy().flatten()
        r3_fd = r3_fd_pinn.detach().cpu().numpy().flatten()
        r1_kwave = r1_fd_kwave.detach().cpu().numpy().flatten()
        r2_kwave = r2_fd_kwave.detach().cpu().numpy().flatten()
        r3_kwave = r3_fd_kwave.detach().cpu().numpy().flatten()

        fig, axes = plt.subplots(3, 1, figsize=(8, 8), sharex=True)

        # ---- r1 ----
        axes[0].plot(t_plot, r1_auto, color='red', label='Autograd from PINN results')
        axes[0].plot(t_plot, r1_fd, color='blue', linestyle='--', label='FD from PINN results')
        axes[0].plot(t_plot, r1_kwave, color='black', linestyle='--', label='FD from K-wave results')
        axes
        axes[0].set_ylabel("r1")
        axes[0].set_title(f"Residuals vs time at x coordinate {x_point}, Step {i}")

        # ---- r2 ----
        axes[1].plot(t_plot, r2_auto, color='red', label='Autograd')
        axes[1].plot(t_plot, r2_fd, color='blue', linestyle='--', label='FD')
        axes[1].plot(t_plot, r2_kwave, color='black', linestyle='--', label='FD from K-wave results')   
        axes[1].set_ylabel("r2")

        # ---- r3 ----
        axes[2].plot(t_plot, r3_auto, color='red', label='Autograd')
        axes[2].plot(t_plot, r3_fd, color='blue', linestyle='--', label='FD')
        axes[2].plot(t_plot, r3_kwave, color='black', linestyle='--', label='FD from K-wave results')
        axes[2].set_ylabel("r3")
        axes[2].set_xlabel("t")

        axes[0].legend()
        plt.tight_layout()

        if save: 
            plt.savefig(f"figures/1d_linear_homo/compare_FD_autograd/{model}/compare_full_residuals_x_{x_point}.png", dpi=300)
        else: 
            plt.show()
        
        plt.close(fig)

    def compare_residual_autograd_fd_for_pinn(self, N_x, N_t, x_point, load_path='checkpoint/model/checkpoint_500000.pt', model='FFE'):  
        x_value = (x_point-1)*self.params.dx
        pinn, _, i = self.load_pinn(load_path=load_path, model=model)
        
        r1_auto_pinn, r2_auto_pinn, r3_auto_pinn, t_physics = self.calculate_residuals_at_x(pinn, N_t, x_value)
        r1_fd_pinn, r2_fd_pinn, r3_fd_pinn, = self.calculate_residuals_FD(pinn, N_x, N_t, x_value)
        self.compare_two_residuals_at_x(i, r1_auto_pinn, r2_auto_pinn, r3_auto_pinn, r1_fd_pinn, r2_fd_pinn, r3_fd_pinn, t_physics, x_point, model=model, save=True)

    def compare_residual_kwave_autograd(self, x_point, load_path='checkpoint/model/checkpoint_500000.pt', model='FFE'):     
        x_value = round((x_point-1)*self.params.dx, 10)
        pinn, _, i = self.load_pinn(load_path=load_path, model=model)

        r1_auto_pinn, r2_auto_pinn, r3_auto_pinn, t_physics, mse_r1_auto_pinn, mse_r2_auto_pinn, mse_r3_auto_pinn = self.calculate_residuals_at_x(pinn, self.params.Nt, x_value)
        r1_fd_kwave, r2_fd_kwave, r3_fd_kwave, mse_r1_fd_kwave, mse_r2_fd_kwave, mse_r3_fd_kwave = self.calculate_residuals_FD_kwave(x_point)
        self.compare_two_residuals_at_x(i, r1_auto_pinn, r2_auto_pinn, r3_auto_pinn, r1_fd_kwave, r2_fd_kwave, r3_fd_kwave, t_physics, x_point, model=model, save=True)
        self.compare_two_mse_at_x(i, mse_r1_auto_pinn, mse_r2_auto_pinn, mse_r3_auto_pinn, mse_r1_fd_kwave, mse_r2_fd_kwave, mse_r3_fd_kwave, t_physics, x_point, model=model, save=True)

    def compare_residual_all(self, x_point, model='FFE'):     
        x_value = (x_point-1)*self.params.dx   
        pinn, _, i = self.load_pinn(load_path=load_path, model=model)

        r1_auto_pinn, r2_auto_pinn, r3_auto_pinn, t_physics = self.calculate_residuals_at_x(pinn, self.params.Nt, x_value)
        r1_fd_pinn, r2_fd_pinn, r3_fd_pinn, = self.calculate_residuals_FD(pinn, self.params.Nx, self.params.Nt, x_value)
        r1_fd_kwave, r2_fd_kwave, r3_fd_kwave = self.calculate_residuals_FD_kwave(x_point)
        self.compare_three_residuals_at_x(i, r1_auto_pinn, r2_auto_pinn, r3_auto_pinn, r1_fd_pinn, r2_fd_pinn, r3_fd_pinn, r1_fd_kwave, r2_fd_kwave, r3_fd_kwave, t_physics, x_point, model=model, save=True)
    
    def print_boundary_loss_at_x(self, x_point, load_path='checkpoint/model/checkpoint_500000.pt', model='FFE'): 
        pinn, _, _ = self.load_pinn(load_path=load_path, model=model)
        loss, mse_u, mse_rho, mse_p= self.compute_boundary_loss_at_x(pinn, x_point)
        print(f"Boundary loss at x_point {x_point}: total {loss:.4e}, mse_u {mse_u:.4e}, mse_rho {mse_rho:.4e}, mse_p {mse_p:.4e}")

