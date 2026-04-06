import torch
import numpy as np
import time

from PINN_1d import *

torch.manual_seed(123)
np.random.seed(123)

steps = 2
interval = 1
end_point = 20000

N_sample_pde = 2048
N_sample_s = 2048
N_sample_src = 2048

lambda_PDE_src = 1e-13

test = PINNTrainer()
pinn, optimiser, start_step = test.load_pinn(load_path=f"checkpoint/FFE/step_{end_point}.pt")
print('finish loading')
final_step = steps + start_step

# test.plot_checkpoint(pinn, i, save=False)

# new_lr = 1e-3
# for param_group in optimiser.param_groups:
#     param_group['lr'] = new_lr

if torch.cuda.is_available():
    torch.cuda.synchronize()

mse_s_history = [0.0] * (steps - 1)
mse_pde_history = [0.0] * (steps - 1)
mse_pde_src_history = [0.0] * (steps - 1)

plot_time = 0.0
start_time = time.time()

for i in range(start_step+1, final_step): 
    optimiser.zero_grad()

    t_range = ((1+i-start_step)/(final_step-start_step)) * test.params.t_end*2

    MSE_S, loss_u, loss_rho, loss_p = test.compute_boundary_loss(pinn, N_sample_s)
    MSE_PDE, r1_ph, r2_ph, r3_ph = test.compute_physical_loss(pinn, N_sample_pde, t_range)
    MSE_src, MSE_PDE_src, r1_src, r2_src, r3_src = test.compute_source_loss(pinn, N_sample_src, t_range)

    idx = i-1-start_step
    mse_s_history[idx] = MSE_S.item()
    mse_pde_history[idx] = MSE_PDE.item()
    mse_pde_src_history[idx] = MSE_PDE_src.item()

    loss = (r2_src**2).mean() + MSE_S
    loss.backward()
    optimiser.step()

    if i % interval == 0:
        if torch.cuda.is_available():
            torch.cuda.synchronize()

        end_time = time.time()- plot_time

        test.print_loss(i, start_time, end_time, loss, loss_u, loss_rho, loss_p, MSE_PDE, r1_ph, r2_ph, r3_ph, MSE_src, MSE_PDE_src, r1_src, r2_src, r3_src)
        
        plot_start_time = time.time()
        test.solver.plot_pinn_result_at_t(step=i, pinn=pinn, check_x_point=10, save=True, save_path=f'figures/1d_linear_homo/FFE_residuals/r2_src_step_{i}_x_10.png')
        plot_time = time.time() - plot_start_time

        test.save_checkpoint(pinn, optimiser, i, start_time, end_time, path=f"checkpoint/FFE_residuals/r2_src_step_{i}_x_10.pt")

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
}, f'data_mse/FFE_residuals/r2_src_checkpoint_{i}_lambda_PDE_src_{lambda_PDE_src}.pt')
print("finished training process. ")
