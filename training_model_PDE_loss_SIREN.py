import torch
import numpy as np
import time

from PINN_1d import *

torch.manual_seed(123)
np.random.seed(123)

steps = 100000
interval = 10000
end_point = 100000

N_sample_pde = 2048
N_sample_s = 2048
N_sample_src = 2048

lambda_r1 = 1
lambda_r2 = 1
lambda_r3 = 1
lambda_src = 1

check_t_point = 20000

test = PINNTrainer()
pinn, optimiser, start_step = test.load_pinn(load_path=f"checkpoint/SIREN/step_{end_point}.pt", model='SIREN')
print('finish loading')
final_step = steps + start_step

mse_s_history, mse_r1_history, mse_r2_history, mse_r3_history, mse_r1_src_history, mse_r2_src_history, mse_r3_src_history, mse_src_history = test.get_full_residuals(steps)

if torch.cuda.is_available():
    torch.cuda.synchronize()

plot_time = 0.0
start_time = time.time()

for i in range(start_step+1, final_step): 
    optimiser.zero_grad()

    t_range = ((1+i-start_step)/(final_step-start_step)) * test.params.t_end*2

    MSE_S, loss_u, loss_rho, loss_p = test.compute_boundary_loss(pinn, N_sample_s)
    mse_r1, mse_r2, mse_r3 = test.compute_physical_loss(pinn, N_sample_pde, t_range)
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

    loss = MSE_S + (mse_r1+mse_r1_src)*lambda_r1 + (mse_r2+mse_r2_src)*lambda_r2 + (mse_r3+mse_r3_src)*lambda_r3 + MSE_src*lambda_src
    loss.backward()
    optimiser.step()

    if i % interval == 0:
        if torch.cuda.is_available():
            torch.cuda.synchronize()

        end_time = time.time()- plot_time

        test.print_loss(i, start_time, end_time, loss, loss_u, loss_rho, loss_p, mse_r1, mse_r2, mse_r3, MSE_src, mse_r1_src, mse_r2_src, mse_r3_src)
        
        plot_start_time = time.time()
        for check_x_point in [10, 510, 1010, 1510]:
            test.solver.plot_pinn_result_at_t(pinn=pinn, step=i, check_x_point=check_x_point, check_t_point=check_t_point, save=True, save_path=f'figures/1d_linear_homo/SIREN/step_{start_step}_{i}_lambda_r1_{lambda_r1}_r2_{lambda_r2}_r3_{lambda_r3}_lambda_PDE_src_{lambda_PDE_src}.png')
        plot_time = time.time() - plot_start_time

        test.save_checkpoint(pinn, optimiser, i, start_time, end_time, path=f"checkpoint/SIREN/step_{start_step}_{i}_lambda_r1_{lambda_r1}_r2_{lambda_r2}_r3_{lambda_r3}_lambda_PDE_src_{lambda_PDE_src}.pt")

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
    save_path = f'data_mse/SIREN/SIREN_loss_checkpoint_{i}_lambda_r1_{lambda_r1}_r2_{lambda_r2}_r3_{lambda_r3}_lambda_src_{lambda_src}.pt'
)
print("finished training process. ")