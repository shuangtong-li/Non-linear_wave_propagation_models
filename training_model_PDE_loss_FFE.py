import torch
import numpy as np
import time

from PINN_1d import *

torch.manual_seed(123)
np.random.seed(123)

steps = 2
interval = 1
end_point = 100000

N_sample_pde = 2048
N_sample_s = 2048
N_sample_src = 2048

lambda_r1 = 1e-16
lambda_r2 = 1e-17
lambda_r3 = 1e-13
lambda_r1_src = 1e-18
lambda_r2_src = 1e-21
lambda_r3_src = 1e-14
lambda_src = 1e-15

check_t_point = 20000

test = PINNTrainer()
pinn, optimiser, start_step = test.load_pinn(load_path=f"checkpoint/FFE/step_{end_point}.pt", model='FFE')
final_step = steps+start_step

mse_s_history, mse_r1_history, mse_r2_history, mse_r3_history, mse_r1_src_history, mse_r2_src_history, mse_r3_src_history, mse_src_history = test.get_full_residuals(steps)

if torch.cuda.is_available():
    torch.cuda.synchronize()

x_start = 20 * test.params.dx
x_end_minus_start = test.params.x_end - x_start

plot_time = 0.0
start_time = time.time()

for i in range(start_step+1, final_step): 
    optimiser.zero_grad()

    progress = (i - start_step) / (final_step - start_step)

    t_range = progress * test.params.t_end * 2
    x_range = x_start + progress * x_end_minus_start

    MSE_S, loss_u, loss_rho, loss_p = test.compute_boundary_loss(pinn, N_sample_s)
    mse_r1, mse_r2, mse_r3 = test.compute_physical_loss(pinn, N_sample_pde, x_range, t_range)
    MSE_src, mse_r1_src, mse_r2_src, mse_r3_src = test.compute_source_loss(pinn, N_sample_src, t_range)

    idx = i-1-start_step
    mse_s_history[idx] = MSE_S.item()
    mse_r1_history[idx] = mse_r1.item()
    mse_r2_history[idx] = mse_r2.item()
    mse_r3_history[idx] = mse_r3.item()
    mse_r1_src_history[idx] = mse_r1_src.item()
    mse_r2_src_history[idx] = mse_r2_src.item()
    mse_r3_src_history[idx] = mse_r3_src.item()
    mse_src_history[idx] = MSE_src.item()

    loss = MSE_S + mse_r1*lambda_r1 + mse_r1_src*lambda_r1_src + mse_r2*lambda_r2 + mse_r2_src*lambda_r2_src + mse_r3*lambda_r3 + mse_r3_src*lambda_r3_src + MSE_src*lambda_src
    loss.backward()
    optimiser.step()

    if i % interval == 0:
        if torch.cuda.is_available():
            torch.cuda.synchronize()

        end_time = time.time()- plot_time

        test.print_loss(i, start_time, end_time, loss, loss_u, loss_rho, loss_p, mse_r1, mse_r2, mse_r3, MSE_src, mse_r1_src, mse_r2_src, mse_r3_src)
        
        plot_start_time = time.time()
        for check_x_point in [10, 510, 1010, 1510]:
            test.solver.plot_pinn_result_at_t(pinn=pinn, step=i, check_x_point=check_x_point, check_t_point=check_t_point, save=True, save_path=f'figures/1d_linear_homo/FFE/step_{start_step}_{i}_lambda_r1_{lambda_r1}_r2_{lambda_r2}_r3_{lambda_r3}_lambda_src_{lambda_src}.png')
        plot_time = time.time() - plot_start_time

        test.save_checkpoint(pinn, optimiser, i, start_time, end_time, path=f"checkpoint/FFE/step_{start_step}_{i}_lambda_r1_{lambda_r1}_r2_{lambda_r2}_r3_{lambda_r3}_lambda_src_{lambda_src}.pt")

test.save_full_residuals(
    final_step, 
    mse_s_history, 
    mse_r1_history, 
    mse_r2_history, 
    mse_r3_history, 
    mse_r1_src_history, 
    mse_r2_src_history, 
    mse_r3_src_history, 
    mse_src_history, 
    save_path=f'data_mse/FFE/FFE_loss_checkpoint_{start_step}_{final_step}_lambda_r1_{lambda_r1}_r2_{lambda_r2}_r3_{lambda_r3}_lambda_src_{lambda_src}.pt'
)

print("finished training process.")