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

assert not isinstance(params, NonlinearHomo1D) or pde_type == "1d_nonlinear_homo"
assert pde_formulation == "supervised_learning"
assert wave_type == f"LW_{params.num_cycles}"


'''neural network settings'''
load_steps = 600_000
final_steps = 1_000_001
interval = 100_000

# steps = 2
# interval = 1

# lr_start = 2e-5
# lr_end   = 1e-6
# transition = int(0.2 * (steps - 1))      # midpoint of decay
# width = int(0.1 * (steps - 1))            # controls smoothness

lr = 1e-3
N_sample_pde = 2048
N_sample_s = 2048


'''create path'''
figure_folder_path = folder_path["figure"]
load_model_folder_path = folder_path["load_model"]
save_model_folder_path = folder_path["save_model"]
load_mse_folder_path = folder_path["load_mse"]
save_mse_folder_path = folder_path["save_mse"]

# for path in [figure_folder_path/f"lr_amsgrad_bs_{N_sample_s}", save_model_folder_path, save_mse_folder_path]: 
#     create_path(path)

mse_load_path = load_mse_folder_path/f"supervised_learning/step_{load_steps}_lr_{lr}_amsgrad_bs_{N_sample_s}.pt"
pinn_load_path = load_model_folder_path/f"supervised_learning/step_{load_steps}_lr_{lr}_amsgrad_bs_{N_sample_s}.pt"

pinn, optimiser, start_step = test.load_pinn(load_path=pinn_load_path, model=model_type, lr=lr)

'''define validation set'''
val_ratio = 0.2
val_times = np.random.choice(
    int(params.Nt * time_sampling_ratio),
    size=int(val_ratio * params.Nt),
    replace=False
)
train_times = np.setdiff1d(np.arange(int(params.Nt * time_sampling_ratio)), val_times)

if torch.cuda.is_available():
    torch.cuda.synchronize()

(
    mse_s_test_history,
    mse_u_test_history,
    mse_rho_test_history,
    mse_p_test_history,

    mse_s_val_history,
    mse_u_val_history,
    mse_rho_val_history,
    mse_p_val_history,

    rel_u_test_history,
    rel_rho_test_history,
    rel_p_test_history,

    rel_u_val_history,
    rel_rho_val_history,
    rel_p_val_history,

    mse_r1_history,
    mse_r2_history,
    mse_r3_history,
    mse_r_history,

) = test.load_full_loss(mse_load_path)

accumulated_plot_time = 0.0
start_time = time.time()

# test.solver.plot_pinn_result_against_kwave_local(pinn=pinn, step=0, time_sampling_ratio=time_sampling_ratio, t_sampling_max=None, save_path=figure_folder_path/f'step_0.png')

for i in range(start_step+1, final_steps): 
    optimiser.zero_grad()

    loss_test, loss_u_test, loss_rho_test, loss_p_test, rel_u_test, rel_rho_test, rel_p_test = test.compute_boundary_loss_with_l2_test(pinn, N_sample_s, train_times)
    loss_val, loss_u_val, loss_rho_val, loss_p_val, rel_u_val, rel_rho_val, rel_p_val = test.compute_boundary_loss_with_l2_test(pinn, N_sample_s, val_times)
    mse_r1, mse_r2, mse_r3 = test.compute_physical_loss_nonlinear_homo(pinn, N_sample_pde, x_min=0.0, x_max=test.params.x_end, t_min=0.0, t_max=test.params.t_end)
    mse_r = test.compute_single_nonlinear_second_order_pde_residual(pinn, N_sample_pde, x_min=0.0, x_max=test.params.x_end, t_min=0.0, t_max=test.params.t_end)

    idx = i-1
    mse_s_test_history[idx] = loss_test.item()
    mse_u_test_history[idx] = loss_u_test.item()
    mse_rho_test_history[idx] = loss_rho_test.item()
    mse_p_test_history[idx] = loss_p_test.item()
    rel_u_test_history[idx] = rel_u_test.item()
    rel_rho_test_history[idx] = rel_rho_test.item()
    rel_p_test_history[idx] = rel_p_test.item()

    mse_s_val_history[idx] = loss_val.item()
    mse_u_val_history[idx] = loss_u_val.item()
    mse_rho_val_history[idx] = loss_rho_val.item()
    mse_p_val_history[idx] = loss_p_val.item()
    rel_u_val_history[idx] = rel_u_val.item()
    rel_rho_val_history[idx] = rel_rho_val.item()
    rel_p_val_history[idx] = rel_p_val.item()

    mse_r1_history[idx] = mse_r1.item()
    mse_r2_history[idx] = mse_r2.item()
    mse_r3_history[idx] = mse_r3.item()
    mse_r_history[idx] = mse_r.item()

    loss_test.backward()
    optimiser.step()
    
    # current_lr = test.get_lr(i, transition, width, lr_start, lr_end)
    # optimiser.param_groups[0]["lr"] = current_lr

    if i % interval == 0:
        if torch.cuda.is_available():
            torch.cuda.synchronize()

        end_time = time.time()

        # test.print_loss(i, start_time, end_time, loss, loss_u, loss_rho, loss_p, mse_r1, mse_r2, mse_r3, mse_r1_src, mse_r2_src, mse_r3_src)
        print(
            f"Step {i:5d} | "
            f"Accumulated time used {end_time - start_time - accumulated_plot_time:.2f} seconds \n"
            f"Total Loss {loss_test.item():.4e} \n"
            f"Loss on u {loss_u_test.item():.4e} | "
            f"Loss on rho {loss_rho_test.item():.4e} | "
            f"Loss on p {loss_p_test.item():.4e} \n"
            f"MSE r1 {mse_r1.mean().item():.4e} | "
            f"MSE r2 {mse_r2.mean().item():.4e} | "
            f"MSE r3 {mse_r3.mean().item():.4e} \n"
        )

        plot_start_time = time.time()
        for check_x_point in [10, 110, 510, 910, 1010, 1110, 1210]:
            test.solver.plot_pinn_result_against_kwave_local(pinn=pinn, step=i, time_sampling_ratio=time_sampling_ratio, t_sampling_max=None, check_x_point=check_x_point, save_path=figure_folder_path/f'lr_{lr}_amsgrad_bs_{N_sample_s}/step_{i}_x_{check_x_point}.png')
        plot_time = time.time() - plot_start_time
        accumulated_plot_time += plot_time

        # test.save_checkpoint(pinn, optimiser, i, start_time, end_time, path=save_folder_path/f'step_{i}_test_7.pt')
        test.save_checkpoint(pinn, optimiser, i, start_time, end_time, path=save_model_folder_path/f'step_{i}_lr_{lr}_amsgrad_bs_{N_sample_s}.pt')
        torch.save({
            'step': i, 
            'mse_s_test_history': mse_s_test_history,
            'mse_u_test_history': mse_u_test_history,
            'mse_rho_test_history': mse_rho_test_history,
            'mse_p_test_history': mse_p_test_history,
            'rel_u_test_history': rel_u_test_history,
            'rel_rho_test_history': rel_rho_test_history,
            'rel_p_test_history': rel_p_test_history,
            'mse_s_val_history': mse_s_val_history,
            'mse_u_val_history': mse_u_val_history,
            'mse_rho_val_history': mse_rho_val_history,
            'mse_p_val_history': mse_p_val_history,
            'rel_u_val_history': rel_u_val_history,
            'rel_rho_val_history': rel_rho_val_history,
            'rel_p_val_history': rel_p_val_history,
            'mse_r1_history': mse_r1_history,
            'mse_r2_history': mse_r2_history,
            'mse_r3_history': mse_r3_history,
            'mse_r_history': mse_r_history,
        }, save_mse_folder_path/f'step_{i}_lr_{lr}_amsgrad_bs_{N_sample_s}.pt')
        print(f"Saved checkpoint at step {i} to {save_model_folder_path/f'step_{i}_lr_{lr}_amsgrad_bs_{N_sample_s}.pt'}")
        
print("finished training process. ")