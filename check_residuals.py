import torch
import numpy as np
import time

from PINN_1d import *

torch.manual_seed(123)
np.random.seed(123)

steps = 50002
interval = 10000

N_sample_s = 2048
N_sample_pde = 2048
N_sample_src = 2048

test = PINNTrainer()
# pinn, optimiser = test.get_pinn()
pinn, optimiser, start_step = test.load_pinn(load_path="checkpoint/loss_epoch/step_50000.pt")

if torch.cuda.is_available():
    torch.cuda.synchronize()

mse_s_history = [0.0] * (steps - 1)
mse_pde_history = [0.0] * (steps - 1)
mse_pde_src_history = [0.0] * (steps - 1)

plot_time = 0.0
start_time = time.time()

for i in range(start_step,start_step+steps): 
    optimiser.zero_grad()

    MSE_S, loss_u, loss_rho, loss_p = test.compute_boundary_loss(pinn, N_sample_s)
    MSE_PDE, r1_ph, r2_ph, r3_ph = test.compute_physical_loss(pinn, N_sample_pde, test.params.t_end)
    MSE_PDE_src, r1_src, r2_src, r3_src = test.compute_physical_loss_src(pinn, N_sample_src, test.params.t_end)
    
    idx = i-1-start_step
    mse_s_history[idx] = MSE_S.item()
    mse_pde_history[idx] = MSE_PDE.item()
    mse_pde_src_history[idx] = MSE_PDE_src.item()
    
    loss = MSE_S + MSE_PDE * 1e-15 + MSE_PDE_src * 1e-18
    loss.backward()
    optimiser.step()

    if i % interval == 0:
        if torch.cuda.is_available():
            torch.cuda.synchronize()

        end_time = time.time()- plot_time
        test.print_loss(i, start_time, end_time, loss, loss_u, loss_rho, loss_p, MSE_PDE, r1_ph, r2_ph, r3_ph, MSE_PDE_src, r1_src, r2_src, r3_src)

        plot_start_time = time.time()
        test.solver.plot_model_result(step=i, pinn=pinn, save=True, save_path=f"figures/1d_linear_homo/loss_epoch/step_{i}_PDE.png")
        test.save_checkpoint(pinn, optimiser, i, start_time, end_time, path=f"checkpoint/loss_epoch/step_{i}_PDE.pt")
        plot_time = time.time() - plot_start_time

test.save_mse(i, mse_s_history, mse_pde_history, mse_pde_src_history)
test.plot_loss_epoch(mse_s_history, mse_pde_history, mse_pde_src_history, i, save=True, label='mse', save_path=f"figures/1d_linear_homo/loss_epoch/mse_result_step_{i}_PDE.png")
    