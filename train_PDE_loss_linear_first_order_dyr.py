import torch
import numpy as np
import time

from PINN_1d import *
from params import BonA_0
from utils import *

random_seed_name = 123
torch.manual_seed(random_seed_name)
np.random.seed(random_seed_name)

'''model settings'''
# PDE loss for k-wave: r1 1e12  r2 1e11  r3 1e8
# PDE loss for k-wave at src: r1 1e13 r2 1e14 r3 1e8
# boundary loss: 1e-3

params = BonA_0()
test = PINNTrainer(params)

'''setting the path to load/save'''
config, folder_path = get_path(params=test.params)

model_type = config["model_type"]
pde_formulation = config["pde_formulation"]
time_sampling_ratio = 0.3

assert params.BonA == 0
assert pde_formulation == "first_order"
print("model_type:", model_type)

'''neural network settings'''
steps = 400_001
interval = 100_000

steps = 2
interval = 1

load_point = 1_000_000
load_lr = 1e-3
lr = 1e-3
N_sample_pde = 2048
N_sample_s = 2048


'''PDE training settings'''
# PDE loss for k-wave: r1 1e12  r2 1e11  r3 1e8
# PDE loss for k-wave at src: r1 1e13 r2 1e14 r3 1e8
# boundary loss: 1e-3

lambda_r1_start= 1e-15
lambda_r2_start= 1e-14
lambda_r3_start= 1e-11

lambda_r1_end= 1e-16
lambda_r2_end= 1e-15
lambda_r3_end= 1e-12

phase_pro = 1
t_min_start_point = 2500
t_max_start_point = 3000
t_min_end_point = 2500
t_max_end_point = 4400
test_name = f"lambda_{lambda_r1_start}_{lambda_r2_start}_{lambda_r3_start}_{lambda_r1_end}_{lambda_r2_end}_{lambda_r3_end}_phase_{phase_pro}_t_{t_min_start_point}_{t_max_start_point}_{t_min_end_point}_{t_max_end_point}"


'''create path'''
figure_folder_path = folder_path["figure"]
load_model_folder_path = folder_path["load_model"]
save_model_folder_path = folder_path["save_model"]
load_mse_folder_path = folder_path["load_mse"]
save_mse_folder_path = folder_path["save_mse"]

for path in [figure_folder_path, save_model_folder_path, save_mse_folder_path]: 
    create_path(path/f'{test_name}')


'''load data'''
load_checkpoint_type = "supervised_learning"
file_name = f"step_{load_point}_lr_{load_lr}_amsgrad_bs_{N_sample_s}.pt"

mse_load_path = load_mse_folder_path/f"{load_checkpoint_type}/{file_name}"
pinn_load_path = load_model_folder_path/f"{load_checkpoint_type}/{file_name}"

pinn, optimiser, start_step, accumulated_time = test.load_pinn(load_path=pinn_load_path, model=model_type, lr=lr)
final_step = steps+start_step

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

mse_s_history = mse_s_test_history
mse_u_history = mse_u_test_history
mse_rho_history = mse_rho_test_history
mse_p_history = mse_p_test_history

rel_u_history = rel_u_test_history
rel_rho_history = rel_rho_test_history
rel_p_history = rel_p_test_history

if torch.cuda.is_available():
    torch.cuda.synchronize()


'''time domain'''
x_min = 0.0
x_max = test.params.x_end

t_min_start = t_min_start_point * test.params.dt
t_max_start = t_max_start_point * test.params.dt
t_min_end = t_min_end_point * test.params.dt
t_max_end = t_max_end_point * test.params.dt

# for check_x_point in [110, 510, 910, 1010, 1110, 1210, 1510]:
#     test.solver.plot_pinn_result_against_kwave_first_order(pinn=pinn, step=start_step, time_sampling_ratio=time_sampling_ratio, check_x_point=check_x_point, save_path=figure_folder_path/f"step_{start_step}_x_{check_x_point}.png")
                
start_time = time.time()

for i in range(start_step+1, final_step): 
    optimiser.zero_grad()
    
    progress = (i - start_step) / (final_step - start_step-1)
    scaled_progress = min(progress / phase_pro, 1.0)

    t_min = t_min_start + scaled_progress * (t_min_end - t_min_start)
    t_max = round(t_max_start + scaled_progress * (t_max_end - t_max_start), 10)

    lambda_r1 = lambda_r1_start + scaled_progress * (lambda_r1_end - lambda_r1_start)
    lambda_r2 = lambda_r2_start + scaled_progress * (lambda_r2_end - lambda_r2_start)
    lambda_r3 = lambda_r3_start + scaled_progress * (lambda_r3_end - lambda_r3_start)


    '''boundary loss'''
    # MSE_S, loss_u, loss_rho, loss_p = test.compute_boundary_loss(pinn, N_sample_s, time_sampling_ratio)
    MSE_S, loss_u, loss_rho, loss_p, rel_u, rel_rho, rel_p = test.compute_boundary_loss_with_l2(pinn, N_sample_s, time_sampling_ratio)

    '''spectral PDE loss (three equations)'''
    # mse_r1, mse_r2, mse_r3 = test.compute_spectral_physical_loss(pinn, N_sample_pde)
    # MSE_PDE = mse_r1*lambda_r1 + mse_r2*lambda_r2 + mse_r3*lambda_r3

    '''PDE loss (three equations)'''
    mse_r1, mse_r2, mse_r3 = test.compute_physical_loss_nonlinear_homo(pinn, N_sample_pde, x_min=x_min, x_max=x_max, t_min=t_min, t_max=t_max)
    MSE_PDE = mse_r1*lambda_r1 + mse_r2*lambda_r2 + mse_r3*lambda_r3
    # mse_r1_src, mse_r2_src, mse_r3_src = test.compute_physical_loss_at_source(pinn, N_sample_src, t_min=t_min, t_max=t_max)
    # MSE_PDE_src = mse_r1_src*lambda_r1_src + mse_r2_src*lambda_r2_src + mse_r3_src*lambda_r3_src 

    '''PDE loss (single equation)'''
    # mse_r = test.compute_single_second_order_pde_residual(pinn, N_sample_pde, x_min=x_min, x_max=x_max, t_min=t_min, t_max=t_max)
    # mse_r_src = test.compute_single_second_order_pde_residual_at_source(pinn, N_sample_src, t_min=t_min, t_max=t_max)
    # MSE_PDE = mse_r * lambda_r
    # MSE_PDE_src = mse_r_src * lambda_r_src
    
    '''period loss, charactistic loss'''
    # MSE_char, MSE_char_u, MSE_char_rho, MSE_char_p = test.compute_characteristic_loss(pinn, N_sample_char, x_min=x_min, x_max=x_max, t_min=t_min, t_max=t_max)
    # MSE_period, MSE_period_u, MSE_period_rho, MSE_period_p = test.compute_periodicity_loss(pinn, N_sample_period, x_min=x_min, x_max=x_max, t_min=t_min, t_max=t_max)
    # MSE_period_2, MSE_period_u, MSE_period_rho, MSE_period_p = test.compute_periodicity_loss_between_trained_and_untrained(pinn, N_sample_period, x_min=x_min, x_max=x_max)
    
    '''pressure source function loss'''
    # MSE_src = test.compute_source_pressure_loss(pinn, N_sample_src, t_min=0.0, t_max=t_max_end)
    
    loss = MSE_S + MSE_PDE
    loss.backward()
    optimiser.step()

    mse_s_history.append(loss.item())
    mse_u_history.append(loss_u.item())
    mse_rho_history.append(loss_rho.item())
    mse_p_history.append(loss_p.item())

    rel_u_history.append(rel_u.item())
    rel_rho_history.append(rel_rho.item())
    rel_p_history.append(rel_p.item())

    mse_r1_history.append(mse_r1.item())
    mse_r2_history.append(mse_r2.item())
    mse_r3_history.append(mse_r3.item())

    if i % interval == 0:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        
        current_accumulated_time = accumulated_time + time.time() - start_time
        print(
            f"Step {i:5d} | "
            f"Time used {current_accumulated_time:.2f} seconds \n"
            f"Total Loss {loss.item():.4e} \n"
            f"Loss on u {loss_u.item():.4e} | "
            f"Loss on rho {loss_rho.item():.4e} | "
            f"Loss on p {loss_p.item():.4e} \n"
            f"Loss on PDE {MSE_PDE.item():.4e} | "
            f"MSE r1 {mse_r1.mean().item():.4e} | "
            f"MSE r2 {mse_r2.mean().item():.4e} | "
            f"MSE r3 {mse_r3.mean().item():.4e} \n"
        )

        for check_x_point in [110, 510, 710, 1010, 1510]:
            test.solver.plot_pinn_result_against_kwave_first_order(pinn=pinn, step=i, time_sampling_ratio=time_sampling_ratio, t_sampling_min=t_min, t_sampling_max=t_max, check_x_point=check_x_point, save_path=figure_folder_path/f"{test_name}/step_{i}_x_{check_x_point}.png")

        test.save_checkpoint(pinn=pinn, optimiser=optimiser, i=i, accumulated_time=current_accumulated_time, path=save_model_folder_path/f"{test_name}/step_{i}.pt")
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
        }, save_mse_folder_path/f'{test_name}/step_{i}.pt')
        print(f"Saved checkpoint at step {i} to {save_mse_folder_path/f'{test_name}/step_{i}.pt'}")

print("finished training process. ")