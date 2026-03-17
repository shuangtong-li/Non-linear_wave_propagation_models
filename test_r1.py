import torch
import numpy as np
import time

from PINN_1d import *

torch.manual_seed(123)
np.random.seed(123)

steps = 100001
interval = 10000

N_sample_pde = 2048
N_sample_s = 2048

test = PINNTrainer()
pinn, optimiser = test.get_pinn_FCN()
# test.plot_checkpoint(pinn, i, save=False)

# new_lr = 1e-4
# for param_group in optimiser.param_groups:
#     param_group['lr'] = new_lr

if torch.cuda.is_available():
    torch.cuda.synchronize()

# mse_s_history = [0.0] * (steps - 1)
# mse_pde_history = [0.0] * (steps - 1)
# mse_pde_src_history = [0.0] * (steps - 1)

plot_time = 0.0
start_time = time.time()

for i in range(1,steps): 
    optimiser.zero_grad()

    loss, loss_u, loss_rho, loss_p = test.compute_boundary_loss(pinn, N_sample_s)

    # r1 = test.compute_r1(pinn, N_sample_pde)
    # r1_mse = (r1**2).mean()

    # r1_src = test.compute_r1_src(pinn, N_sample_pde)
    # r1_src_mse = (r1_src**2).mean()

    # loss = r1_mse + r1_src_mse
    loss.backward()
    optimiser.step()

    if i % interval == 0:
        if torch.cuda.is_available():
            torch.cuda.synchronize()

        end_time = time.time()- plot_time

        print('loss', loss.item())
        # print('r1', r1_mse.item())
        # print('r1_src', r1_src_mse.item())
        
        plot_start_time = time.time()
        test.solver.plot_model_result(step=i, pinn=pinn, save=True, save_path=f'figures/1d_linear_homo/check_residuals_FCN/FCN_step_{i}.png')
        plot_time = time.time() - plot_start_time

        test.save_checkpoint(pinn, optimiser, i, start_time, end_time, path=f"checkpoint/test_fcn/step_{i}.pt")
        # test.plot_checkpoint(pinn, i, save=True, path=f'figures/1d_linear_homo/check_residuals/r1_step_{i}.png')