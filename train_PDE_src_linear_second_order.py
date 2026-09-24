import torch
import numpy as np
import time

from PINN_1d import *
from params import BonA_0
from utils import *

random_seed_name = 123
torch.manual_seed(random_seed_name)
np.random.seed(random_seed_name)

params = BonA_0()
test = PINNTrainer(params)

'''setting the path to load/save'''
config, folder_path = get_path(params=test.params)

model_type = config["model_type"]
pde_formulation = config["pde_formulation"]

assert params.BonA == 0
assert pde_formulation == "second_order_src"
print("model_type:", model_type)


'''neural network settings'''
steps = 1_000_001
interval = 100_000

# steps = 10_001
# interval = 1000

# steps = 2
# interval = 1

lr = 1e-3
N_sample_pde = 2048
N_sample_src = 2048

pinn, optimiser = test.get_pinn(model=model_type, lr=lr)


'''PDE training settings'''
# PDE loss for k-wave: r1 1e12  r2 1e11  r3 1e8
# PDE loss for k-wave at src: r1 1e13 r2 1e14 r3 1e8
# boundary loss: 1e-3

# lambda_r_start = 1e-8
# lambda_r_end = 1e-9
phase_pro = 1
t_max_end_point = 10000
x_max_end_point = 1520

lambda_r = 1e-9
test_name = f"t_{t_max_end_point}_x_{x_max_end_point}_phase_{phase_pro}_lambda_r_{lambda_r}"

# if lambda_r_start == lambda_r_end:
#     lambda_r = lambda_r_start
#     test_name = f"lambda_{lambda_r}_phase_{phase_pro}_t_{t_min_start_point}_{t_max_start_point}_{t_min_end_point}_{t_max_end_point}"

'''create path'''
figure_folder_path = folder_path["figure"]
save_model_folder_path = folder_path["save_model"]
save_mse_folder_path = folder_path["save_mse"]

for path in [figure_folder_path, save_model_folder_path, save_mse_folder_path]: 
    create_path(path/f"{test_name}")

mse_r_history = [0.0] * (steps - 1)
mse_r_src_history = [0.0] * (steps - 1)


'''time domain'''
x_min = 0.0
x_max = test.params.x_end

t_min_start = 0
t_min_end = 0
t_max_start = 0
t_max_end = t_max_end_point * test.params.dt

x_min_start = test.params.x0
x_min_end = 0
x_max_start = test.params.x0
x_max_end = x_max_end_point * test.params.dx

# for check_x_point in [110, 510, 910, 1010, 1110, 1210, 1510]:
#     test.solver.plot_pinn_result_no_data(pinn=pinn, step=0, check_x_point=check_x_point, save_path=figure_folder_path/f"step_0_x_{check_x_point}.png")

if torch.cuda.is_available():
    torch.cuda.synchronize()

start_time = time.time()

'''start training'''
for i in range(1, 10001):
    optimiser.zero_grad()

    loss = test.compute_source_pressure_loss_hat(pinn, N_sample_src)
    loss.backward()
    optimiser.step()
    if i % interval == 0:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        
        for check_x_point in [10, 110, 510, 1010, 1510]:
            test.solver.plot_pinn_result_no_data(pinn=pinn, step=i, check_x_point=check_x_point, save_path=figure_folder_path/f"{test_name}/step_{i}_x_{check_x_point}.png")

for i in range(10001, steps): 
    optimiser.zero_grad()
    
    progress = (i - 10001) / (steps - 10001)
    scaled_progress = min(progress / phase_pro, 1.0)
    # scaled_progress = progress

    x_min = round(x_min_start + scaled_progress * (x_min_end - x_min_start), 10)
    x_max = round(x_max_start + scaled_progress * (x_max_end - x_max_start), 10)
    t_min = round(t_min_start + scaled_progress * (t_min_end - t_min_start), 10)
    t_max = round(t_max_start + scaled_progress * (t_max_end - t_max_start), 10)

    # lambda_r = lambda_r_start + scaled_progress * (lambda_r_end - lambda_r_start)

    '''boundary loss'''
    # MSE_S, loss_u, loss_rho, loss_p = test.compute_boundary_loss(pinn, N_sample_s, time_sampling_ratio)
    # MSE_S, loss_u, loss_rho, loss_p, rel_u, rel_rho, rel_p = test.compute_boundary_loss_with_l2(pinn, N_sample_s, time_sampling_ratio)

    '''spectral PDE loss (three equations)'''
    # mse_r1, mse_r2, mse_r3 = test.compute_spectral_physical_loss(pinn, N_sample_pde)
    # MSE_PDE = mse_r1*lambda_r1 + mse_r2*lambda_r2 + mse_r3*lambda_r3

    '''PDE loss (three equations)'''
    # mse_r1, mse_r2, mse_r3 = test.compute_physical_loss_nonlinear_homo(pinn, N_sample_pde, x_min=x_min, x_max=x_max, t_min=t_min, t_max=t_max)
    # MSE_PDE = mse_r1*lambda_r1 + mse_r2*lambda_r2 + mse_r3*lambda_r3
    # mse_r1_src, mse_r2_src, mse_r3_src = test.compute_physical_loss_at_source(pinn, N_sample_src, t_min=t_min, t_max=t_max)
    # MSE_PDE_src = mse_r1_src*lambda_r1_src + mse_r2_src*lambda_r2_src + mse_r3_src*lambda_r3_src 

    '''PDE loss (single equation)'''
    # mse_r = test.compute_physical_loss_nonlinear_homo_p(pinn, N_sample_pde, x_min=x_min, x_max=x_max, t_min=t_min, t_max=t_max)
    # MSE_PDE = mse_r * lambda_r
    mse_r = test.compute_single_linear_second_order_pde_residual(pinn, N_sample_pde, x_min=x_min, x_max=x_max, t_min=t_min, t_max=t_max)
    MSE_PDE = mse_r * lambda_r

    '''PDE loss on src (single equation)'''
    # mse_r = test.compute_physical_loss_nonlinear_homo_p(pinn, N_sample_pde, x_min=x_min, x_max=x_max, t_min=t_min, t_max=t_max)
    # MSE_PDE = mse_r * lambda_r
    # mse_r = test.compute_single_linear_second_order_pde_residual_at_source(pinn, N_sample_src, t_min=t_min, t_max=t_max)
    # MSE_PDE_src = mse_r * lambda_r
    
    '''period loss, charactistic loss'''
    # MSE_char, MSE_char_u, MSE_char_rho, MSE_char_p = test.compute_characteristic_loss(pinn, N_sample_char, x_min=x_min, x_max=x_max, t_min=t_min, t_max=t_max)
    # MSE_period, MSE_period_u, MSE_period_rho, MSE_period_p = test.compute_periodicity_loss(pinn, N_sample_period, x_min=x_min, x_max=x_max, t_min=t_min, t_max=t_max)
    # MSE_period_2, MSE_period_u, MSE_period_rho, MSE_period_p = test.compute_periodicity_loss_between_trained_and_untrained(pinn, N_sample_period, x_min=x_min, x_max=x_max)
    
    '''pressure source function loss'''
    mse_src = test.compute_source_pressure_loss_hat(pinn, N_sample_src)
    
    loss = MSE_PDE + mse_src
    loss.backward()
    optimiser.step()

    idx = i-1
    mse_r_history[idx] = mse_r.item()
    mse_r_src_history[idx] = mse_src.item()


    if i % interval == 0:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        
        accumulated_time = time.time() - start_time
        print(
            f"Step {i:5d} | "
            f"Time used {accumulated_time:.2f} seconds \n"
            f"Total Loss {loss.item():.4e} \n"
            f"MSE src {mse_src.mean().item():.4e} | "
            f"MSE r {mse_r.mean().item():.4e} \n"
        )

        for check_x_point in [10, 50, 110, 150]:
            test.solver.plot_pinn_result_no_data(pinn=pinn, step=i, t_sampling_min=t_min, t_sampling_max=t_max, check_x_point=check_x_point, save_path=figure_folder_path/f"{test_name}/step_{i}_x_{check_x_point}.png")

        test.save_checkpoint(pinn=pinn, optimiser=optimiser, i=i, accumulated_time=accumulated_time, path=save_model_folder_path/f"{test_name}/step_{i}.pt")
        torch.save({
            'mse_r_history': mse_r_history,
            'mse_r_src_history': mse_r_src_history,
        }, save_mse_folder_path/f"{test_name}/step_{i}.pt")
        print(f"Saved checkpoint at step {i} to {save_mse_folder_path/f'{test_name}/step_{i}.pt'}")

print("finished training process. ")