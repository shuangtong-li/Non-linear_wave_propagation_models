import torch
import numpy as np
import time

from PINN_1d import *

torch.manual_seed(123)
np.random.seed(123)

steps = 5001
interval = 5000
end_point = 100000

N_sample_pde = 2048
N_sample_s = 2048
N_sample_src = 2048
N_sample_char = 2048

lambda_r = 1e-12
lambda_r_src = 1e-14
lambda_src = 1e-15

check_t_point = 20000

test = PINNTrainer()
pinn, optimiser, start_step = test.load_pinn(load_path=f"checkpoint/FFE/step_{end_point}.pt", model='FFE')
final_step = steps+start_step

mse_s_history = [0.0] * (steps - 1)
mse_r_history = [0.0] * (steps - 1)
mse_r_src_history = [0.0] * (steps - 1)
mse_src_history = [0.0] * (steps - 1)
mse_char_history = [0.0] * (steps - 1)

if torch.cuda.is_available():
    torch.cuda.synchronize()

plot_time = 0.0
start_time = time.time()

for i in range(start_step+1, final_step): 
    optimiser.zero_grad()

    t_range = (i - start_step) / (final_step - start_step) * test.params.t_end*2

    MSE_S, loss_u, loss_rho, loss_p = test.compute_boundary_loss(pinn, N_sample_s)
    mse_r= test.compute_single_residual(pinn, N_sample_pde, t_range)
    mse_r_src = test.compute_single_residual_at_source(pinn, N_sample_src, t_range)
    # mse_r1_src, mse_r2_src, mse_r3_src = test.compute_source_sample_loss(pinn, N_sample_src, t_range)
    MSE_src =  test.compute_source_pressure_loss(pinn, N_sample_src, t_range)
    MSE_char, MSE_char_u, MSE_char_rho, MSE_char_p = test.compute_characteristic_loss(pinn, N_sample_char, t_range)

    idx = i-1-start_step
    mse_s_history[idx] = MSE_S.item()
    mse_r_history[idx] = mse_r.item()
    mse_r_src_history[idx] = mse_r_src.item()
    mse_src_history[idx] = MSE_src.item()
    mse_char_history[idx] = MSE_char.item()

    loss = MSE_S + lambda_r * mse_r + lambda_r_src * mse_r_src + lambda_src * MSE_src + MSE_char

    loss.backward()
    optimiser.step()

    if i % interval == 0:
        if torch.cuda.is_available():
            torch.cuda.synchronize()

        end_time = time.time()- plot_time

        print(
            f"Step {i:5d} | "
            f"Accumulated time used {end_time - start_time:.2f} seconds \n"
            f"Total Loss {loss.item():.4e} \n"
            f"Loss on u {loss_u.item():.4e} | "
            f"Loss on rho {loss_rho.item():.4e} | "
            f"Loss on p {loss_p.item():.4e} \n"
            # f"MSE r1 {mse_r1.mean().item():.4e} | "
            # f"MSE r2 {mse_r2.mean().item():.4e} | "
            # f"MSE r3 {mse_r3.mean().item():.4e} \n"
            f"MSE r {mse_r.mean().item():.4e} \n" 
            f"MSE char {MSE_char.mean().item():.4e} \n"
            f"MSE r_src {mse_r_src.mean().item():.4e} \n"
            f"Loss on src {MSE_src.item():.4e} \n"
            # f"MSE r1_src {mse_r1_src.mean().item():.4e} | "
            # f"MSE r2_src {mse_r2_src.mean().item():.4e} | "
            # f"MSE r3_src {mse_r3_src.mean().item():.4e}"
        )

        plot_start_time = time.time()
        for check_x_point in [10, 510, 1010, 1510]:
            test.solver.plot_pinn_result_at_t(pinn=pinn, step=i, check_x_point=check_x_point, check_t_point=check_t_point, save=True, save_path=f'figures/1d_linear_homo/single_PDE/step_{start_step}_{i}_lambda_r_{lambda_r}_lambda_r_src_{lambda_r_src}_lambda_src_{lambda_src}.png')
        plot_time = time.time() - plot_start_time

print("finished training process.")