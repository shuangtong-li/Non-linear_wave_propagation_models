import torch
import numpy as np
import time

from PINN_1d import *

torch.manual_seed(123)
np.random.seed(123)

steps = 10001
interval = 2000

N_sample_pde = 1024
N_sample_src = 2048

test = PINNTrainer()
pinn, optimiser, i = test.load_pinn(end_point=500000)

# test.plot_checkpoint(pinn, i, save=False)

new_lr = 1e-3
for param_group in optimiser.param_groups:
    param_group['lr'] = new_lr

if torch.cuda.is_available():
    torch.cuda.synchronize()

# mse_s_history = [0.0] * (steps - 1)
# mse_pde_history = [0.0] * (steps - 1)
# mse_pde_src_history = [0.0] * (steps - 1)

check_x_point = 10

plot_time = 0.0
start_time = time.time()

for i in range(1,steps): 
    optimiser.zero_grad()

    # r2 = test.compute_r2(pinn, N_sample_pde)
    # r2_mse = (r2**2).mean() 

    r2_src = test.compute_r2_src(pinn, N_sample_src)
    r2_src_mse = (r2_src**2).mean()

    # loss = r2_mse + r2_src_mse
    loss = r2_src_mse
    loss.backward()
    optimiser.step()

    if i % interval == 0:
        if torch.cuda.is_available():
            torch.cuda.synchronize()

        end_time = time.time()- plot_time

        # print('loss', loss.item())
        # print('r2', r2_mse.item())
        print('r2_src', r2_src_mse.item())
        
        plot_start_time = time.time()
        test.solver.plot_model_result(step=i, pinn=pinn, check_x_point=check_x_point, save=True, save_path=f'figures/1d_linear_homo/check_residuals/r2_step_{i}_x_{check_x_point}_{new_lr}_src.png')
        plot_time = time.time() - plot_start_time

        # test.save_checkpoint(pinn, optimiser, i, start_time, end_time, path=f"checkpoint/residuals/r2_step_{i}_x_{check_x_point}_{new_lr}_combined")
        test.save_checkpoint(pinn, optimiser, i, start_time, end_time, path=f"checkpoint/residuals/r2_step_{i}_x_{check_x_point}_{new_lr}_src.pt")
        # test.plot_checkpoint(pinn, i, save=True, path=f'figures/1d_linear_homo/check_residuals/r2_step_{i}.png')