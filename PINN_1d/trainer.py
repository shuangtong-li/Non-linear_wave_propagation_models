import torch
import torch.nn as nn
import numpy as np
import time
import matplotlib.pyplot as plt

from .model import FourierPINN, StandardPINN, SIRENPINN
from .solver import WavePropagation1D
from params import LinearHomo1D

class PINNTrainer(): 
    def __init__(self, params: LinearHomo1D = LinearHomo1D()):
        self.params = params
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print("Using device:", self.device)
        if torch.cuda.is_available():
            print("GPU:", torch.cuda.get_device_name(0))
        self.solver = WavePropagation1D(params)

    def get_pinn_FFE(self): 
        '''initialise PINN with Fourier feature encoding.'''
        pinn = FourierPINN(in_dim=2, n_freq=64, hidden=128, layers=4).to(self.device)
        optimiser = torch.optim.Adam(pinn.parameters(), lr=1e-3)
        return pinn, optimiser
    
    def get_pinn_FCN(self): 
        '''initialise stardard PINN without Fourier feature encoding.'''
        pinn = StandardPINN(in_dim=2, hidden=128, layers=4).to(self.device)
        optimiser = torch.optim.Adam(pinn.parameters(), lr=1e-3)
        return pinn, optimiser
    
    def get_pinn_SIREN(self): 
        '''initialise PINN with sine activation function (SIREN).'''
        pinn = SIRENPINN(in_dim=2, hidden=128, layers=4, omega_0=30).to(self.device)
        optimiser = torch.optim.Adam(pinn.parameters(), lr=1e-3)
        return pinn, optimiser
    
    def load_pinn(self, start_point=None, end_point=20000, lambda_PDE=1, lambda_PDE_src=1, load_path=None):
        if load_path: 
            checkpoint = torch.load(load_path)
        elif start_point is None: 
            checkpoint = torch.load(f'checkpoint/model/checkpoint_{end_point}.pt')
        else: 
            checkpoint = torch.load(f'checkpoint/physical_loss/loss_checkpoint_{start_point}_{end_point}_lambda_PDE_{lambda_PDE}_lambda_PDE_src_{lambda_PDE_src}.pt') 

        pinn = FourierPINN(in_dim=2, n_freq=64, hidden=128, layers=4).to(self.device)
        pinn.load_state_dict(checkpoint['model_state_dict'])
        optimiser = torch.optim.Adam(pinn.parameters(), lr=1e-3)
        optimiser.load_state_dict(checkpoint['optimizer_state_dict'])
        i = checkpoint['step']
        # mse_s_history = checkpoint['mse_s_history']
        # mse_pde_history = checkpoint['mse_pde_history']
        # mse_pde_src_history = checkpoint['mse_pde_src_history']
        # r1_ph_history = [r1_ph_history]
        # r2_ph_history = [r2_ph_history]
        # r3_ph_history = [r3_ph_history]
        # r1_src_history = [r1_src_history]
        # r2_src_history = [r2_src_history]
        # r3_src_history = [r3_src_history]
        # return pinn, optimiser, i, mse_s_history, mse_pde_history, mse_pde_src_history, r1_ph_history, r2_ph_history, r3_ph_history, r1_src_history, r2_src_history, r3_src_history
        return pinn, optimiser, i

    def load_mse(self, start_point=None, end_point=40000):
        if start_point is None: 
            loss_checkpoint = torch.load(f'data/loss_checkpoint_{end_point}.pt')
        else: 
            loss_checkpoint = torch.load(f'data/loss_checkpoint_{start_point}_{end_point}.pt') 

        mse_s_history = loss_checkpoint['mse_s_history']
        mse_pde_history = loss_checkpoint['mse_pde_history']
        mse_pde_src_history = loss_checkpoint['mse_pde_src_history']

        return mse_s_history, mse_pde_history, mse_pde_src_history

    def plot_checkpoint(self, pinn, i, save=False, path=None):    
        self.solver.plot_model_result(pinn=pinn, step=i, save=save, save_path=path)

    def save_checkpoint(self, pinn, optimiser, i, start_time, end_time, path=None):
        if path is None: 
            path = f"checkpoint/loss_checkpoint_{i}.pt"
        torch.save({
            'step': i,
            'model_state_dict': pinn.state_dict(),
            'optimizer_state_dict': optimiser.state_dict(),
            'start_time': start_time, 
            'end_time': end_time,
        }, path)
    
    def save_mse(self, i, mse_s_history, mse_pde_history, mse_pde_src_history): 
        torch.save({
            'step': i, 
            'mse_s_history': mse_s_history,
            'mse_pde_history': mse_pde_history,
            'mse_pde_src_history': mse_pde_src_history, 
            # 'r1_ph_history': r1_ph_history,
            # 'r2_ph_history': r2_ph_history,
            # 'r3_ph_history': r3_ph_history,
            # 'r1_src_history': r1_src_history,
            # 'r2_src_history': r2_src_history,
            # 'r3_src_history': r3_src_history,        
        }, f'data/loss_checkpoint_{i}.pt')

    def compute_boundary_loss(self, pinn, N_sample_s): 
        X, Y = self.solver.sample_batch(N_sample_s, self.device)
        pred = pinn(X)

        loss_u = nn.MSELoss()(pred[:, 0], Y[:, 0])
        loss_rho = nn.MSELoss()(pred[:, 1], Y[:, 1])
        loss_p = nn.MSELoss()(pred[:, 2], Y[:, 2])

        loss = loss_u + loss_rho + loss_p

        return loss, loss_u, loss_rho, loss_p
    
    def compute_physical_loss(self, pinn, N_sample_pde, t_range): 
        x_physics = self.params.x_end * torch.rand(N_sample_pde, 1, device=self.device)
        t_physics = t_range * torch.rand(N_sample_pde, 1, device=self.device)
        x_physics.requires_grad_(True)
        t_physics.requires_grad_(True)

        x_physics_hat, t_physics_hat, _, _, _ = self.solver.scale(x=x_physics, t=t_physics)
        xt_physics_hat = torch.cat([x_physics_hat, t_physics_hat], dim=1)

        pred_physics = pinn(xt_physics_hat)
        u_physics_hat = pred_physics[:,0:1]
        rho_physics_hat = pred_physics[:,1:2]
        p_physics_hat = pred_physics[:,2:3]
    
        r1_ph, r2_ph, r3_ph = self.solver.residuals_scaled(x_physics_hat, t_physics_hat, u_physics_hat, p_physics_hat, rho_physics_hat)
        MSE_PDE = (r1_ph**2 + r2_ph**2 + r3_ph**2).mean() 

        return MSE_PDE, r1_ph, r2_ph, r3_ph
    
    def compute_r1(self, pinn, N_sample_pde, t_range=None): 
        x_physics = self.params.x_end * torch.rand(N_sample_pde, 1, device=self.device, requires_grad=True)
        t_physics = self.params.t_end * torch.rand(N_sample_pde, 1, device=self.device, requires_grad=True)

        x_physics_hat, t_physics_hat, _, _, _ = self.solver.scale(x=x_physics, t=t_physics)
        xt_physics_hat = torch.cat([x_physics_hat, t_physics_hat], dim=1)

        pred_physics = pinn(xt_physics_hat)
        u_physics_hat = pred_physics[:,0:1]
        rho_physics_hat = pred_physics[:,1:2]
        p_physics_hat = pred_physics[:,2:3]
    
        r1 = self.solver.compute_r1_scaled(x_physics_hat, t_physics_hat, u_physics_hat, p_physics_hat, rho_physics_hat)

        return r1

    def compute_r2(self, pinn, N_sample_pde, t_range=None): 
        x_physics = self.params.x_end * torch.rand(N_sample_pde, 1, device=self.device, requires_grad=True)
        t_physics = self.params.t_end * torch.rand(N_sample_pde, 1, device=self.device, requires_grad=True)

        x_physics_hat, t_physics_hat, _, _, _ = self.solver.scale(x=x_physics, t=t_physics)
        xt_physics_hat = torch.cat([x_physics_hat, t_physics_hat], dim=1)

        pred_physics = pinn(xt_physics_hat)
        u_physics_hat = pred_physics[:,0:1]
        rho_physics_hat = pred_physics[:,1:2]
        p_physics_hat = pred_physics[:,2:3]
    
        r2 = self.solver.compute_r2_scaled(x_physics_hat, t_physics_hat, u_physics_hat, p_physics_hat, rho_physics_hat)

        return r2

    def compute_r3(self, pinn, N_sample_pde, t_range=None): 
        x_physics = self.params.x_end * torch.rand(N_sample_pde, 1, device=self.device, requires_grad=True)
        t_physics = self.params.t_end * torch.rand(N_sample_pde, 1, device=self.device, requires_grad=True)

        x_physics_hat, t_physics_hat, _, _, _ = self.solver.scale(x=x_physics, t=t_physics)
        xt_physics_hat = torch.cat([x_physics_hat, t_physics_hat], dim=1)

        pred_physics = pinn(xt_physics_hat)
        u_physics_hat = pred_physics[:,0:1]
        rho_physics_hat = pred_physics[:,1:2]
        p_physics_hat = pred_physics[:,2:3]
    
        r3 = self.solver.compute_r3_scaled(x_physics_hat, t_physics_hat, u_physics_hat, p_physics_hat, rho_physics_hat)

        return r3
      
    def compute_physical_loss_src(self, pinn, N_sample_src, t_range): 
        x_src = torch.full((N_sample_src, 1), self.params.x0, device=self.device, requires_grad=True)
        t_src = torch.rand(N_sample_src, 1, device=self.device, requires_grad=True) * t_range
        
        x_src_hat, t_src_hat, _, _, _ = self.solver.scale(x=x_src, t=t_src)
        xt_src_hat = torch.cat([x_src_hat, t_src_hat], dim=1)

        pred_src = pinn(xt_src_hat)
        u_src_hat = pred_src[:,0:1]
        rho_src_hat = pred_src[:,1:2]
        p_src_hat = pred_src[:,2:3]

        r1_src, r2_src, r3_src = self.solver.residuals_scaled(x_src_hat, t_src_hat, u_src_hat, p_src_hat, rho_src_hat)
        MSE_PDE_src = (r1_src**2 + r2_src**2 + r3_src**2).mean()

        return MSE_PDE_src, r1_src, r2_src, r3_src

    def compute_r1_src(self, pinn, N_sample_src, t_range=None): 
        x_physics = torch.full((N_sample_src, 1), self.params.x0, device=self.device, requires_grad=True)
        t_physics = self.params.t_end * torch.rand(N_sample_src, 1, device=self.device, requires_grad=True)

        x_physics_hat, t_physics_hat, _, _, _ = self.solver.scale(x=x_physics, t=t_physics)
        xt_physics_hat = torch.cat([x_physics_hat, t_physics_hat], dim=1)

        pred_physics = pinn(xt_physics_hat)
        u_physics_hat = pred_physics[:,0:1]
        rho_physics_hat = pred_physics[:,1:2]
        p_physics_hat = pred_physics[:,2:3]
    
        r1 = self.solver.compute_r1_scaled(x_physics_hat, t_physics_hat, u_physics_hat, p_physics_hat, rho_physics_hat)

        return r1

    def compute_r2_src(self, pinn, N_sample_src, t_range=None): 
        x_physics = torch.full((N_sample_src, 1), self.params.x0, device=self.device, requires_grad=True)
        t_physics = self.params.t_end * torch.rand(N_sample_src, 1, device=self.device, requires_grad=True)

        x_physics_hat, t_physics_hat, _, _, _ = self.solver.scale(x=x_physics, t=t_physics)
        xt_physics_hat = torch.cat([x_physics_hat, t_physics_hat], dim=1)

        pred_physics = pinn(xt_physics_hat)
        u_physics_hat = pred_physics[:,0:1]
        rho_physics_hat = pred_physics[:,1:2]
        p_physics_hat = pred_physics[:,2:3]
    
        r2 = self.solver.compute_r2_scaled(x_physics_hat, t_physics_hat, u_physics_hat, p_physics_hat, rho_physics_hat)

        return r2

    def compute_r3_src(self, pinn, N_sample_src, t_range=None): 
        x_physics = torch.full((N_sample_src, 1), self.params.x0, device=self.device, requires_grad=True)
        t_physics = self.params.t_end * torch.rand(N_sample_src, 1, device=self.device, requires_grad=True)

        x_physics_hat, t_physics_hat, _, _, _ = self.solver.scale(x=x_physics, t=t_physics)
        xt_physics_hat = torch.cat([x_physics_hat, t_physics_hat], dim=1)

        pred_physics = pinn(xt_physics_hat)
        u_physics_hat = pred_physics[:,0:1]
        rho_physics_hat = pred_physics[:,1:2]
        p_physics_hat = pred_physics[:,2:3]
    
        r3 = self.solver.compute_r3_scaled(x_physics_hat, t_physics_hat, u_physics_hat, p_physics_hat, rho_physics_hat)

        return r3
    
    def print_loss(self, i, start_time, end_time, loss, loss_u, loss_rho, loss_p, MSE_PDE, r1_ph, r2_ph, r3_ph, MSE_PDE_src, r1_src, r2_src, r3_src): 
        print(
            f"Step {i:5d} | "
            f"Accumulated time used {end_time - start_time:.2f} seconds \n"
            f"Total Loss {loss.item():.4e} | \n"
            f"Loss on u {loss_u.item():.4e} | "
            f"Loss on rho {loss_rho.item():.4e} | "
            f"Loss on p {loss_p.item():.4e} | \n"
            f"Loss on PDE {MSE_PDE.item():.4e} | "
            f'r1 {r1_ph.mean().item():.4e}, r2 {r2_ph.mean().item():.4e}, r3 {r3_ph.mean().item():.4e} \n'
            f"Loss on PDE_src {MSE_PDE_src.item():.4e} \n"
            f'r1_src {r1_src.mean().item():.4e}, r2_src {r2_src.mean().item():.4e}, r3_src {r3_src.mean().item():.4e}'
        )

    def test_pinn_1(self, N_sample_s=2048, N_sample_pde=2048, N_sample_src=2048, traning_step=20000, save=False):
        '''
        test the first part of the pinn (only boundary loss).
        '''
        torch.manual_seed(123)
        np.random.seed(123)

        pinn, optimiser = self.get_pinn()

        steps = traning_step + 1
        interval = 1000
        
        '''
        start training
        '''
        if torch.cuda.is_available():
            torch.cuda.synchronize()

        # mse_s_history = []
        # mse_pde_history = []
        # mse_pde_src_history = []
        # r1_ph_history = []
        # r2_ph_history = []
        # r3_ph_history = []
        # r1_src_history = []
        # r2_src_history = []
        # r3_src_history = []

        mse_s_history = [0.0] * (steps - 1)
        mse_pde_history = [0.0] * (steps - 1)
        mse_pde_src_history = [0.0] * (steps - 1)
                
        plot_time = 0.0
        start_time = time.time()

        '''first part of training (only MSE_S)'''
        for i in range(1,steps):
            optimiser.zero_grad()
            
            loss, loss_u, loss_rho, loss_p = self.compute_boundary_loss(pinn, N_sample_s)
            MSE_PDE, r1_ph, r2_ph, r3_ph = self.compute_physical_loss(pinn, N_sample_pde, t_range=self.params.t_end)
            MSE_PDE_src, r1_src, r2_src, r3_src = self.compute_physical_loss_src(pinn, N_sample_src, t_range=self.params.t_end)

            idx = i-1
            mse_s_history[idx] = loss.item()
            mse_pde_history[idx] = MSE_PDE.item()
            mse_pde_src_history[idx] = MSE_PDE_src.item()
            
            # mse_s_history.append(loss.item())
            # mse_pde_history.append(MSE_PDE.item())
            # mse_pde_src_history.append(MSE_PDE_src.item())
            # r1_ph_history.append(r1_ph)
            # r2_ph_history.append(r2_ph)
            # r3_ph_history.append(r3_ph)
            # r1_src_history.append(r1_src)
            # r2_src_history.append(r2_src)
            # r3_src_history.append(r3_src)
            
            loss.backward()
            optimiser.step()

            '''plot the result as training progresses'''
            if i % interval == 0:
                if torch.cuda.is_available():
                    torch.cuda.synchronize()

                end_time = time.time()- plot_time

                self.print_loss(i, start_time, end_time, loss, loss_u, loss_rho, loss_p, MSE_PDE, r1_ph, r2_ph, r3_ph, MSE_PDE_src, r1_src, r2_src, r3_src)
                
                plot_start_time = time.time()
                self.solver.plot_model_result(step=i, pinn=pinn, save=save)
                plot_time = time.time() - plot_start_time
                
                torch.save({
                    'step': i,
                    'model_state_dict': pinn.state_dict(),
                    'optimizer_state_dict': optimiser.state_dict(),
                    'start_time': start_time, 
                    'end_time': end_time,
                    # 'mse_s_history': mse_s_history,
                    # 'mse_pde_history': mse_pde_history,
                    # 'mse_pde_src_history': mse_pde_src_history, 
                    # 'r1_ph_history': r1_ph_history,
                    # 'r2_ph_history': r2_ph_history,
                    # 'r3_ph_history': r3_ph_history,
                    # 'r1_src_history': r1_src_history,
                    # 'r2_src_history': r2_src_history,
                    # 'r3_src_history': r3_src_history,
                }, f'checkpoint/loss_checkpoint_{i}.pt')
        
        torch.save({
            'step': i, 
            'mse_s_history': mse_s_history,
            'mse_pde_history': mse_pde_history,
            'mse_pde_src_history': mse_pde_src_history, 
            # 'r1_ph_history': r1_ph_history,
            # 'r2_ph_history': r2_ph_history,
            # 'r3_ph_history': r3_ph_history,
            # 'r1_src_history': r1_src_history,
            # 'r2_src_history': r2_src_history,
            # 'r3_src_history': r3_src_history,        
        }, f'data/loss_checkpoint_{i}.pt')
                
    def test_pinn_2(self, start_point=None, N_sample_s=2048, N_sample_pde=2048, N_sample_src=2048, traning_step=50000, lambda_values=[1,1,1,3,6,3], save=False):
        '''
        test the first part of the pinn (only boundary loss).
        '''
        # torch.manual_seed(123)
        # np.random.seed(123)

        if start_point == None: 
            pinn, optimiser = self.get_pinn()
            i = 0
            start_point = 0
        else: 
            pinn, optimiser, i = self.load_pinn(start_point=start_point, end_point=start_point)
        
        steps = i + traning_step + 1
        interval = 10000
        '''
        start training
        '''
        if torch.cuda.is_available():
            torch.cuda.synchronize()

        mse_s_history = [0.0] * (traning_step)
        mse_pde_history = [0.0] * (traning_step)
        mse_pde_src_history = [0.0] * (traning_step)

        plot_time = 0.0
        start_time = time.time()

        t_range=self.params.t_end # fix later

        '''second part of training (only MSE_S)'''
        for i in range(i,steps):
            optimiser.zero_grad()
            # t_range = i/steps

            MSE_S, loss_u, loss_rho, loss_p = self.compute_boundary_loss(pinn, N_sample_s)
            r1_ph, r2_ph, r3_ph = self.compute_physical_loss(pinn, N_sample_pde, t_range)
            r1_src, r2_src, r3_src = self.compute_physical_loss_src(pinn, N_sample_src, t_range)
            
            res_ph = torch.cat([r1_ph, r2_ph, r3_ph], dim=1)
            lambda_ph = torch.tensor(lambda_values[:3], device=res_ph.device, dtype=res_ph.dtype)
            MSE_PDE = torch.mean((res_ph**2) @ lambda_ph)

            res_src = torch.cat([r1_src, r2_src, r3_src], dim=1)
            lambda_src = torch.tensor(lambda_values[3:], device=res_src.device, dtype=res_src.dtype)            
            MSE_PDE_src = torch.mean((res_src**2) @ lambda_src)
            
            idx = i-1
            mse_s_history[idx] = MSE_S.item()
            mse_pde_history[idx] = MSE_PDE.item()
            mse_pde_src_history[idx] = MSE_PDE_src.item()

            # loss = MSE_S + lambda_PDE*MSE_PDE + lambda_PDE_src*MSE_PDE_src
            loss = MSE_PDE + MSE_PDE_src
            
            loss.backward()
            optimiser.step()

            '''plot the result as training progresses'''
            if i % interval == 0:
                if torch.cuda.is_available():
                    torch.cuda.synchronize()

                end_time = time.time()- plot_time

                self.print_loss(i, start_time, end_time, loss, loss_u, loss_rho, loss_p, MSE_PDE, r1_ph, r2_ph, r3_ph, MSE_PDE_src, r1_src, r2_src, r3_src)
                
                plot_start_time = time.time()
                self.solver.plot_model_result(step=i, pinn=pinn, save=save, save_path=f'figures/1d_linear_homo/test/test_step_{i}_lambda_{lambda_values}.png')
                plot_time = time.time() - plot_start_time
                
                torch.save({
                    'step': i,
                    'model_state_dict': pinn.state_dict(),
                    'optimizer_state_dict': optimiser.state_dict(),
                    'start_time': start_time, 
                    'end_time': end_time,
                    # 'mse_s_history': mse_s_history,
                    # 'mse_pde_history': mse_pde_history,
                    # 'mse_pde_src_history': mse_pde_src_history, 
                    # 'r1_ph_history': r1_ph_history,
                    # 'r2_ph_history': r2_ph_history,
                    # 'r3_ph_history': r3_ph_history,
                    # 'r1_src_history': r1_src_history,
                    # 'r2_src_history': r2_src_history,
                    # 'r3_src_history': r3_src_history,
                }, f'checkpoint/physical_loss/loss_checkpoint_{start_point}_{i}_lambda_{lambda_values}.pt')
        
            torch.save({
                'step': i, 
                'mse_s_history': mse_s_history,
                'mse_pde_history': mse_pde_history,
                'mse_pde_src_history': mse_pde_src_history, 
                # 'r1_ph_history': r1_ph_history,
                # 'r2_ph_history': r2_ph_history,
                # 'r3_ph_history': r3_ph_history,
                # 'r1_src_history': r1_src_history,
                # 'r2_src_history': r2_src_history,
                # 'r3_src_history': r3_src_history,        
            }, f'data/loss_checkpoint_physical_loss_{i}_lambda_{lambda_values}.pt')

    def plot_loss_epoch(self, loss_1, loss_2, loss_3, i, save=False, label=None, save_path=None):
        plt.figure(figsize=(8,5))

        if label == 'mse': 
            plt.plot(loss_1, label="MSE_S", color='black')
            plt.plot(loss_2, label="MSE_PDE", color='blue')
            plt.plot(loss_3, label="MSE_PDE_SRC", color='red')
        
        elif label == 'physical_loss': 
            plt.plot(loss_1, label="r1_ph", color='black')
            plt.plot(loss_2, label="r2_ph", color='blue')
            plt.plot(loss_3, label="r3_ph", color='red')

        elif label == 'physical_loss_src': 
            plt.plot(loss_1, label="r1_src", color='black')
            plt.plot(loss_2, label="r2_src", color='blue')
            plt.plot(loss_3, label="r3_src", color='red')
        
        # # vertical line separating two training stages
        # plt.axvline(x=int(i/2), linestyle="--", linewidth=2, label="Stage switch")

        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.yscale("log")
        plt.legend()
        plt.tight_layout()

        if save:
            plt.savefig(save_path, dpi=300)
        else:
            plt.show()

    def plot_loss_checkpoint(self, start_point=20000, end_point=40000, save=False):
        _, _, i, mse_s_history, mse_pde_history, mse_pde_src_history, r1_ph_history, r2_ph_history, r3_ph_history, r1_src_history, r2_src_history, r3_src_history = self.load_pinn(start_point=start_point, end_point=end_point)
        print(f"Loading checkpoint at step {i} successfully.")
        self.plot_loss_epoch(mse_s_history, mse_pde_history, mse_pde_src_history, i, save=save, label='MSE') 
        self.plot_loss_epoch(r1_ph_history, r2_ph_history, r3_ph_history, i, save=save, label='physical_loss') 
        self.plot_loss_epoch(r1_src_history, r2_src_history, r3_src_history, i, save=save, label='physical_loss_src') 

    def calculate_residuals(self, pinn, i, x_point=None, save=False): 
        if x_point is None: 
            x_point = self.params.detector_pos

        '''compute MSE_PDE'''
        x_physics = torch.full((self.params.Nt, 1), self.params.dx*(x_point-1), device=self.device, requires_grad=True)
        t_physics = torch.linspace(0.0, self.params.t_end, self.params.Nt, device=self.device).unsqueeze(1)
        x_physics.requires_grad_(True)
        t_physics.requires_grad_(True)

        x_physics_hat, t_physics_hat, _, _, _ = self.solver.scale(x=x_physics, t=t_physics)
        xt_physics_hat = torch.cat([x_physics_hat, t_physics_hat], dim=1)

        pred_physics = pinn(xt_physics_hat)
        u_physics_hat = pred_physics[:,0:1]
        rho_physics_hat = pred_physics[:,1:2]
        p_physics_hat = pred_physics[:,2:3]

        r1_ph, r2_ph, r3_ph = self.solver.residuals_scaled(x_physics_hat, t_physics_hat, u_physics_hat, p_physics_hat, rho_physics_hat)
        print(f"Mean residuals: r1 {r1_ph.mean().item():.4e}, r2 {r2_ph.mean().item():.4e}, r3 {r3_ph.mean().item():.4e}")

        return r1_ph, r2_ph, r3_ph, t_physics, x_point
    
    def calculate_residuals_FD(self, pinn, x_point=None): 
        if x_point is None: 
            x_point = self.params.detector_pos

        '''compute MSE_PDE'''
        x_center = self.params.dx * (x_point - 1)
        x_backward = self.params.dx * (x_point - 2)
        x_forward  = self.params.dx * (x_point)

        x_physics = torch.full((self.params.Nt,1), x_center, device=self.device, requires_grad=True)
        x_physics_backward = torch.full((self.params.Nt,1), x_backward, device=self.device)
        x_physics_forward  = torch.full((self.params.Nt,1), x_forward, device=self.device)
        
        t_physics = torch.linspace(0.0, self.params.t_end, self.params.Nt, device=self.device).unsqueeze(1)
        
        # x_physics.requires_grad_(True)
        # t_physics.requires_grad_(True)

        u_c, rho_c, p_c = self.eval_model(x_physics, t_physics, pinn)
        u_b, rho_b, p_b = self.eval_model(x_physics_backward, t_physics, pinn)
        u_f, rho_f, p_f = self.eval_model(x_physics_forward, t_physics, pinn)
        
        '''time derivatives'''
        dudt = torch.zeros_like(u_c)
        drhodt = torch.zeros_like(rho_c)
        dudt[1:-1] = (u_c[2:] - u_c[:-2]) / (2*self.params.dt)
        drhodt[1:-1] = (rho_c[2:] - rho_c[:-2]) / (2*self.params.dt)

        '''boundary for time derivatives'''
        dudt[0]  = (u_c[1] - u_c[0]) / self.params.dt
        dudt[-1] = (u_c[-1] - u_c[-2]) / self.params.dt

        drhodt[0]  = (rho_c[1] - rho_c[0]) / self.params.dt
        drhodt[-1] = (rho_c[-1] - rho_c[-2]) / self.params.dt

        '''spatial derivatives'''
        div_p   = (p_f - p_b) / (2*self.params.dx)
        div_u   = (u_f - u_b) / (2*self.params.dx)
        div_rho = (rho_f - rho_b) / (2*self.params.dx)

        '''source'''
        SM_val = self.solver.S_M(x_physics, t_physics).squeeze()

        '''residuals'''
        r1 = dudt + (1.0/self.params.rho0) * div_p
        r2 = drhodt + (2*rho_c + self.params.rho0) * div_u + u_c * div_rho - SM_val
        r3 = p_c - self.params.c0**2 * rho_c

        return r1, r2, r3
    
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

    def plot_residuals_at_x(self, r1_ph, r2_ph, r3_ph, t_physics, x_point, save=False): 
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

        plt.tight_layout()

        if save: 
            plt.savefig(f"figures/1d_linear_homo/residuals/residuals_x_{x_point}.png", dpi=300)
        else: 
            plt.show()
    
    def compare_residuals_at_x(self, r1_ph, r2_ph, r3_ph, r1_fd, r2_fd, r3_fd, t_physics, x_point, save=False): 
        t_plot = t_physics.detach().cpu().numpy().flatten()
        r1_plot = r1_ph.detach().cpu().numpy().flatten()
        r2_plot = r2_ph.detach().cpu().numpy().flatten()
        r3_plot = r3_ph.detach().cpu().numpy().flatten()
        r1_fd = r1_fd.detach().cpu().numpy().flatten()
        r2_fd = r2_fd.detach().cpu().numpy().flatten()
        r3_fd = r3_fd.detach().cpu().numpy().flatten()

        fig, axes = plt.subplots(3, 1, figsize=(8, 8), sharex=True)

        # ---- r1 ----
        axes[0].plot(t_plot, r1_plot, color='red', label='Autograd')
        axes[0].plot(t_plot, r1_fd, color='blue', linestyle='--', label='FD')
        axes[0].set_ylabel("r1")
        axes[0].set_title(f"Residuals vs time at x = {x_point}, Step {i}")

        # ---- r2 ----
        axes[1].plot(t_plot, r2_plot, color='red', label='Autograd')
        axes[1].plot(t_plot, r2_fd, color='blue', linestyle='--', label='FD')
        axes[1].set_ylabel("r2")

        # ---- r3 ----
        axes[2].plot(t_plot, r3_plot, color='red', label='Autograd')
        axes[2].plot(t_plot, r3_fd, color='blue', linestyle='--', label='FD')
        axes[2].set_ylabel("r3")
        axes[2].set_xlabel("t")

        axes[0].legend()
        plt.tight_layout()

        if save: 
            plt.savefig(f"figures/1d_linear_homo/residuals/compare_residuals_x_{x_point}.png", dpi=300)
        else: 
            plt.show()

    def gen_compare_residual(self, x_point=10):        
        pinn, optimiser, i = self.load_pinn(start_point=None, end_point=500000)
        r1_ph, r2_ph, r3_ph, t_physics, x_point = self.calculate_residuals(pinn, i, x_point)
        r1_fd, r2_fd, r3_fd, = self.calculate_residuals_FD(pinn, x_point)
        self.compare_residuals_at_x(r1_ph, r2_ph, r3_ph, r1_fd, r2_fd, r3_fd, t_physics, x_point, save=True)
