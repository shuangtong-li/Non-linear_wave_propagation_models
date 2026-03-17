import torch
import numpy as np
import time

from PINN_1d import *

torch.manual_seed(123)
np.random.seed(123)

steps = 10001
interval = 2000

N_sample_s = 2048
N_sample_pde = 2048
N_sample_src = 2048

test = PINNTrainer()
pinn, optimiser= test.get_pinn()

if torch.cuda.is_available():
    torch.cuda.synchronize()

for i in range(1,steps): 
    optimiser.zero_grad()

    MSE_S, loss_u, loss_rho, loss_p = test.compute_boundary_loss(pinn, N_sample_s)
    MSE_PDE, r1_ph, r2_ph, r3_ph = test.compute_physical_loss(pinn, N_sample_pde, test.params.t_end)
    MSE_PDE_src, r1_src, r2_src, r3_src = test.compute_physical_loss_src(pinn, N_sample_src, test.params.t_end)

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