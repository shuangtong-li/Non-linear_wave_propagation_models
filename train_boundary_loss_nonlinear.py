import torch
import numpy as np
import time

from PINN_1d import *
from utils import get_path, create_path
from params import *

torch.manual_seed(123)
np.random.seed(123)

params = NonlinearHomo1D()
test = PINNTrainer(params)

'''setting the path to load/save'''
config, folder_path = get_path(params=test.params)

pde_type = config["pde_type"]
model_type = config["model_type"]
wave_type = config["wave_type"]
pde_formulation = config["pde_formulation"]
time_sampling_ratio = config["time_sampling_ratio"]

assert not isinstance(params, LinearHomo1D) or pde_type == "1d_linear_homo"
assert not isinstance(params, NonlinearHomo1D) or pde_type == "1d_nonlinear_homo"
assert pde_formulation == "supervised_learning"
assert wave_type == f"LW_{params.num_cycles}"

figure_folder_path = folder_path["figure"]
save_model_folder_path = folder_path["save_model"]
save_mse_folder_path = folder_path["save_mse"]

for path in [figure_folder_path/f"lr_{lr}_bs_{N_sample_s}", save_model_folder_path, save_mse_folder_path]: 
    create_path(path)

'''neural network settings'''
steps = 1000001
interval = 100000

# steps = 2
# interval = 1

lr_start = 1e-3
lr_end   = 1e-5
transition = 400_000      # midpoint of decay
width = 100_000           # controls smoothness

N_sample_pde = 4096
N_sample_s = 4096

pinn, optimiser = test.get_pinn(model=model_type, lr=lr)

if torch.cuda.is_available():
    torch.cuda.synchronize()

mse_s_history = [0.0] * (steps - 1)
mse_u_history = [0.0] * (steps - 1)
mse_rho_history = [0.0] * (steps - 1)
mse_p_history = [0.0] * (steps - 1)
rel_u_history = [0.0] * (steps - 1)
rel_rho_history = [0.0] * (steps - 1)
rel_p_history = [0.0] * (steps - 1)
mse_r1_history = [0.0] * (steps - 1)
mse_r2_history = [0.0] * (steps - 1)
mse_r3_history = [0.0] * (steps - 1)
mse_r_history = [0.0] * (steps - 1)

plot_time = 0.0
start_time = time.time()

# test.solver.plot_pinn_result_against_kwave_local(pinn=pinn, step=0, time_sampling_ratio=time_sampling_ratio, t_sampling_max=None, save_path=figure_folder_path/f'step_0.png')

for i in range(1, steps): 
    optimiser.zero_grad()

    loss, loss_u, loss_rho, loss_p, rel_u, rel_rho, rel_p = test.compute_boundary_loss_with_l2(pinn, N_sample_s, time_sampling_ratio)
    mse_r1, mse_r2, mse_r3 = test.compute_physical_loss_nonlinear_homo(pinn, N_sample_pde, x_min=0.0, x_max=test.params.x_end, t_min=0.0, t_max=test.params.t_end)
    mse_r = test.compute_single_nonlinear_second_order_pde_residual(pinn, N_sample_pde, x_min=x_min, x_max=x_max, t_min=t_min, t_max=t_max)

    idx = i-1
    mse_s_history[idx] = loss.item()
    mse_u_history[idx] = loss_u.item()
    mse_rho_history[idx] = loss_rho.item()
    mse_p_history[idx] = loss_p.item()
    rel_u_history[idx] = rel_u.item()
    rel_rho_history[idx] = rel_rho.item()
    rel_p_history[idx] = rel_p.item()
    mse_r1_history[idx] = mse_r1.item()
    mse_r2_history[idx] = mse_r2.item()
    mse_r3_history[idx] = mse_r3.item()
    mse_r_history[idx] = mse_r.item()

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
            # f"MSE r1_src {mse_r1_src.mean().item():.4e} | "
            # f"MSE r2_src {mse_r2_src.mean().item():.4e} | "
            # f"MSE r3_src {mse_r3_src.mean().item():.4e}"
        )

        plot_start_time = time.time()
        for check_x_point in [10, 110, 510, 910, 1010, 1110, 1210]:
            test.solver.plot_pinn_result_against_kwave_local(pinn=pinn, step=i, time_sampling_ratio=time_sampling_ratio, t_sampling_max=None, check_x_point=check_x_point, save_path=figure_folder_path/f'step_{i}_x_{check_x_point}_lr_{lr}_bs_{N_sample_s}_scale_{round(test.solver.u_scale,2)}_{round(test.solver.rho_scale,2)}_{round(test.solver.p_scale,2)}.png')
        plot_time = time.time() - plot_start_time

        # test.save_checkpoint(pinn, optimiser, i, start_time, end_time, path=save_folder_path/f'step_{i}_test_7.pt')
        test.save_checkpoint(pinn, optimiser, i, start_time, end_time, path=save_model_folder_path/f'lr_{lr}_bs_{N_sample_s}/step_{i}_lr_{lr}_bs_{N_sample_s}_scale_{round(test.solver.u_scale,2)}_{round(test.solver.rho_scale,2)}_{round(test.solver.p_scale,2)}.pt')

        torch.save({
            'step': i, 
            'mse_s_history': mse_s_history,
            'mse_u_history': mse_u_history,
            'mse_rho_history': mse_rho_history,
            'mse_p_history': mse_p_history,
            'rel_u_history': rel_u_history,
            'rel_rho_history': rel_rho_history,
            'rel_p_history': rel_p_history,
            'mse_r1_history': mse_r1_history,
            'mse_r2_history': mse_r2_history,
            'mse_r3_history': mse_r3_history,
            'mse_r_history': mse_r_history,
        }, save_mse_folder_path/f'step_{i}_lr_{lr}_bs_{N_sample_s}_scale_{round(test.solver.u_scale,2)}_{round(test.solver.rho_scale,2)}_{round(test.solver.p_scale,2)}.pt')

print("finished training process. ")