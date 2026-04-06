import torch
import numpy as np
import time

from PINN_1d import *

torch.manual_seed(123)
np.random.seed(123)

steps = 20001
interval = 10000

N_sample_pde = 2048
N_sample_s = 2048
N_sample_src = 2048

lambda_r1 = 1
lambda_r2 = 1
lambda_r3 = 1
lambda_PDE_src = 1e-18
lambda_src = 1

test = PINNTrainer()
pinn, optimiser = test.get_pinn_SIREN()

if torch.cuda.is_available():
    torch.cuda.synchronize()

mse_s_history = [0.0] * (steps - 1)
mse_r1_history = [0.0] * (steps - 1)
mse_r2_history = [0.0] * (steps - 1)
mse_r3_history = [0.0] * (steps - 1)
mse_pde_src_history = [0.0] * (steps - 1)

plot_time = 0.0
start_time = time.time()

for i in range(1, steps): 
    optimiser.zero_grad()

    loss, loss_u, loss_rho, loss_p = test.compute_boundary_loss(pinn, N_sample_s)
    mse_r1, mse_r2, mse_r3 = test.compute_physical_loss(pinn, N_sample_pde, test.params.t_end)
    MSE_src, MSE_PDE_src, r1_src, r2_src, r3_src = test.compute_source_loss(pinn, N_sample_src, test.params.t_end)

    idx = i-1
    mse_s_history[idx] = loss.item()
    mse_r1_history[idx] = mse_r1.item()
    mse_r2_history[idx] = mse_r2.item()
    mse_r3_history[idx] = mse_r3.item()
    mse_pde_src_history[idx] = MSE_src.item()
    
    loss.backward()
    optimiser.step()

    if i % interval == 0:
        if torch.cuda.is_available():
            torch.cuda.synchronize()

        end_time = time.time()- plot_time

        test.print_loss(i, start_time, end_time, loss, loss_u, loss_rho, loss_p, mse_r1, mse_r2, mse_r3, MSE_PDE_src, r1_src, r2_src, r3_src)
        
        plot_start_time = time.time()
        test.solver.plot_model_result(pinn=pinn, step=i, save=True, save_path=f'figures/1d_linear_homo/SIREN/step_{i}.png')
        plot_time = time.time() - plot_start_time

        test.save_checkpoint(pinn, optimiser, i, start_time, end_time, path=f"checkpoint/SIREN/step_{i}.pt")

torch.save({
    'step': i, 
    'mse_s_history': mse_s_history,
    'mse_pde_src_history': mse_pde_src_history, 
    'mse_r1_history': mse_r1_history,
    'mse_r2_history': mse_r2_history,
    'mse_r3_history': mse_r3_history,       
}, f'data_mse/SIREN/SIREN_loss_checkpoint_{i}.pt')

print("finished training process. ")