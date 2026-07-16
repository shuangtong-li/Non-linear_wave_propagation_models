import torch
import numpy as np
import time
from pathlib import Path

from PINN_1d import *

torch.manual_seed(123)
np.random.seed(123)

steps = 2
interval = 1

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

# mse_s_history = [0.0] * (steps - 1)
# mse_r1_history = [0.0] * (steps - 1)
# mse_r2_history = [0.0] * (steps - 1)
# mse_r3_history = [0.0] * (steps - 1)
# mse_r1_src_history = [0.0] * (steps - 1)
# mse_r2_src_history = [0.0] * (steps - 1)
# mse_r3_src_history = [0.0] * (steps - 1)

figure_folder_path = Path(f'figures/1d_linear_homo/SIREN/Nt_{test.params.Nt}_Nx_{test.params.Nx}')
check_folder_path = Path(f"checkpoint/SIREN/Nt_{test.params.Nt}_Nx_{test.params.Nx}")
mse_folder_path = Path(f'data_mse/SIREN/Nt_{test.params.Nt}_Nx_{test.params.Nx}')

figure_folder_path.mkdir(parents=True, exist_ok=True)
check_folder_path.mkdir(parents=True, exist_ok=True)
mse_folder_path.mkdir(parents=True, exist_ok=True)

plot_time = 0.0
start_time = time.time()

for i in range(1, steps): 
    optimiser.zero_grad()

    loss, loss_u, loss_rho, loss_p = test.compute_boundary_loss(pinn, N_sample_s)
    mse_r1, mse_r2, mse_r3 = test.compute_physical_loss(pinn, N_sample_pde, x_min=0.0, x_max=test.params.x_end, t_min=0.0, t_max=test.params.t_end)
    mse_r1_src, mse_r2_src, mse_r3_src = test.compute_source_sample_loss(pinn, N_sample_src, t_min=0.0, t_max=test.params.t_end)

    # idx = i-1
    # mse_s_history[idx] = loss.item()
    # mse_r1_history[idx] = mse_r1.item()
    # mse_r2_history[idx] = mse_r2.item()
    # mse_r3_history[idx] = mse_r3.item()
    # mse_r1_src_history[idx] = mse_r1_src.item()
    # mse_r2_src_history[idx] = mse_r2_src.item()
    # mse_r3_src_history[idx] = mse_r3_src.item()    
    
    loss.backward()
    optimiser.step()

    if i % interval == 0:
        if torch.cuda.is_available():
            torch.cuda.synchronize()

        end_time = time.time()- plot_time

        # test.print_loss(i, start_time, end_time, loss, loss_u, loss_rho, loss_p, mse_r1, mse_r2, mse_r3, mse_r1_src, mse_r2_src, mse_r3_src)
        print(
            f"Step {i:5d} | "
            f"Accumulated time used {end_time - start_time:.2f} seconds \n"
            f"Total Loss {loss.item():.4e} \n"
            f"Loss on u {loss_u.item():.4e} | "
            f"Loss on rho {loss_rho.item():.4e} | "
            f"Loss on p {loss_p.item():.4e} \n"
            f"MSE r1 {mse_r1.mean().item():.4e} | "
            f"MSE r2 {mse_r2.mean().item():.4e} | "
            f"MSE r3 {mse_r3.mean().item():.4e} \n"
            f"MSE r1_src {mse_r1_src.mean().item():.4e} | "
            f"MSE r2_src {mse_r2_src.mean().item():.4e} | "
            f"MSE r3_src {mse_r3_src.mean().item():.4e}"
        )

        plot_start_time = time.time()
        test.solver.plot_pinn_result_at_t(pinn=pinn, step=i, save=True, save_path=f'figures/1d_linear_homo/SIREN/Nt_{test.params.Nt}_Nx_{test.params.Nx}/step_{i}.png')
        plot_time = time.time() - plot_start_time

        test.save_checkpoint(pinn, optimiser, i, start_time, end_time, path=f"checkpoint/SIREN/Nt_{test.params.Nt}_Nx_{test.params.Nx}/step_{i}.pt")

# torch.save({
#     'step': i, 
#     'mse_s_history': mse_s_history,
#     'mse_r1_history': mse_r1_history,
#     'mse_r2_history': mse_r2_history,
#     'mse_r3_history': mse_r3_history,
#     'mse_r1_src_history': mse_r1_src_history,
#     'mse_r2_src_history': mse_r2_src_history,
#     'mse_r3_src_history': mse_r3_src_history,
# }, f'data_mse/SIREN/Nt_{test.params.Nt}_Nx_{test.params.Nx}/loss_checkpoint_{i}.pt')

print("finished training process. ")