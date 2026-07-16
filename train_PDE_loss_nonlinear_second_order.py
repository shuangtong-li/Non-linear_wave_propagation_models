import torch
import numpy as np
import time

from second_order_setting import *
from PINN_1d import *
from params import NonlinearHomo1D
from utils import get_path, create_path

random_seed_name = 123
torch.manual_seed(random_seed_name)
np.random.seed(random_seed_name)

load_lr = 1e-4
new_lr = 1e-4
N_sample_pde = 4096
N_sample_s = 4096

# PDE loss for k-wave: r1 1e12  r2 1e11  r3 1e8
# PDE loss for k-wave at src: r1 1e13 r2 1e14 r3 1e8
# boundary loss: 1e-3

lambda_values = test_12()
test_name = lambda_values.test_name
lambda_r = lambda_values.lambda_r
phase_pro = lambda_values.phase_pro
t_min_start_point = lambda_values.t_min_start_point
t_max_start_point = lambda_values.t_max_start_point
t_min_end_point = lambda_values.t_min_end_point
t_max_end_point = lambda_values.t_max_end_point

steps = lambda_values.steps
load_point = 1000000
interval = 10000

# steps = 100001
# interval = 20000
# steps = 2
# interval = 1

test = PINNTrainer(NonlinearHomo1D())
config, folder_path = get_path(params=test.params)

model_type = config["model_type"]
wave_type = config["wave_type"]
pde_formulation = config["pde_formulation"]
time_sampling_ratio = config["time_sampling_ratio"]

assert pde_formulation == "second_order"
assert wave_type == f"LW_{test.params.num_cycles}"

figure_folder_path = folder_path["figure"]
load_model_folder_path = folder_path["load_model"]
save_model_folder_path = folder_path["save_model"]
load_mse_folder_path = folder_path["load_mse"]
save_mse_folder_path = folder_path["save_mse"]

for path in [figure_folder_path, save_model_folder_path, save_mse_folder_path]: 
    create_path(path/f'{test_name}')

mse_load_path = load_mse_folder_path/f"supervised_learning/step_{load_point}_lr_{load_lr}_bs_{N_sample_s}_scale_{round(test.solver.u_scale,2)}_{round(test.solver.rho_scale,2)}_{round(test.solver.p_scale,2)}.pt"
pinn_load_path = load_model_folder_path/f"supervised_learning/step_{load_point}_lr_{load_lr}_bs_{N_sample_s}_scale_{round(test.solver.u_scale,2)}_{round(test.solver.rho_scale,2)}_{round(test.solver.p_scale,2)}.pt"

load_path = load_model_folder_path/f"supervised_learning/step_{load_point}_lr_{load_lr}_{new_lr}_bs_{N_sample_s}_scale_{round(test.solver.u_scale,2)}_{round(test.solver.rho_scale,2)}_{round(test.solver.p_scale,2)}.pt"
# load_path = load_model_folder_path/f"supervised_learning/step_{load_point}.pt"
# load_path = load_folder_path/f"test_7/step_{load_point}_lambda_{lambda_r}.pt"
pinn, optimiser, start_step = test.load_pinn(load_path=pinn_load_path, model=model_type, lr=new_lr)
final_step = steps+start_step

# mse_s_history, mse_u_history, mse_rho_history, mse_p_history, _, _, _, mse_r_history, rel_u_history, rel_rho_history, rel_p_history = test.load_full_loss(load_path=mse_load_path)

if torch.cuda.is_available():
    torch.cuda.synchronize()

check_t_point = 10000

x_min = 0.0
x_max = test.params.x_end

t_min_start = t_min_start_point * test.params.dt
t_max_start = t_max_start_point * test.params.dt
t_min_end = t_min_end_point * test.params.dt
t_max_end = t_max_end_point * test.params.dt

# for check_x_point in [110, 510, 910, 1010, 1110, 1210, 1510]:
#     test.solver.plot_pinn_result_against_kwave_local(pinn=pinn, step=start_step, time_sampling_ratio=time_sampling_ratio, check_x_point=check_x_point, save_path=figure_folder_path/f"step_{start_step}_x_{check_x_point}.png")
                
plot_time = 0.0
start_time = time.time()

for i in range(start_step+1, final_step): 
    optimiser.zero_grad()
    
    progress = (i - start_step) / (final_step - start_step-1)
    scaled_progress = min(progress / phase_pro, 1.0)
    # scaled_progress = progress

    t_min = t_min_start + scaled_progress * (t_min_end - t_min_start)
    t_max = round(t_max_start + scaled_progress * (t_max_end - t_max_start), 10)

    '''boundary loss'''
    # MSE_S, loss_u, loss_rho, loss_p = test.compute_boundary_loss(pinn, N_sample_s, time_sampling_ratio)
    MSE_S, loss_u, loss_rho, loss_p, rel_u, rel_rho, rel_p = test.compute_boundary_loss_with_l2(pinn, N_sample_s, time_sampling_ratio)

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
    mse_r = test.compute_single_nonlinear_second_order_pde_residual(pinn, N_sample_pde, x_min=x_min, x_max=x_max, t_min=t_min, t_max=t_max)
    MSE_PDE = mse_r * lambda_r
    
    '''period loss, charactistic loss'''
    # MSE_char, MSE_char_u, MSE_char_rho, MSE_char_p = test.compute_characteristic_loss(pinn, N_sample_char, x_min=x_min, x_max=x_max, t_min=t_min, t_max=t_max)
    # MSE_period, MSE_period_u, MSE_period_rho, MSE_period_p = test.compute_periodicity_loss(pinn, N_sample_period, x_min=x_min, x_max=x_max, t_min=t_min, t_max=t_max)
    # MSE_period_2, MSE_period_u, MSE_period_rho, MSE_period_p = test.compute_periodicity_loss_between_trained_and_untrained(pinn, N_sample_period, x_min=x_min, x_max=x_max)
    
    '''pressure source function loss'''
    # MSE_src = test.compute_source_pressure_loss(pinn, N_sample_src, t_min=0.0, t_max=t_max_end)
    
    loss = MSE_S + MSE_PDE
    loss.backward()
    optimiser.step()

    # mse_s_history.append(loss.item())
    # mse_u_history.append(loss_u.item())
    # mse_rho_history.append(loss_rho.item())
    # mse_p_history.append(loss_p.item())
    # rel_u_history.append(rel_u.item())
    # rel_rho_history.append(rel_rho.item())
    # rel_p_history.append(rel_p.item())
    # mse_r_history.append(mse_r.item())

    if i % interval == 0:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        
        print("t_min: ", t_min, "t_max: ", t_max, "progress", progress, "step: ", i)
        end_time = time.time()- plot_time

        print(
            f"Step {i:5d} | "
            f"Accumulated time used {end_time - start_time:.2f} seconds \n"
            f"Total Loss {loss.item():.4e} \n"
            f"Loss on u {loss_u.item():.4e} | "
            f"Loss on rho {loss_rho.item():.4e} | "
            f"Loss on p {loss_p.item():.4e} \n"
            f"Loss on PDE {MSE_PDE.item():.4e} | "
            # f"Loss on PDE at source {MSE_PDE_src.item():.4e} \n"  
            # f"MSE r1 {mse_r1.mean().item():.4e} | "
            # f"MSE r2 {mse_r2.mean().item():.4e} | "
            # f"MSE r3 {mse_r3.mean().item():.4e} \n"
            f"MSE r {mse_r.mean().item():.4e} \n"
            # f"MSE r1 on source {mse_r1_src.mean().item():.4e} | "
            # f"MSE r2 on source {mse_r2_src.mean().item():.4e} | "
            # f"MSE r3 on source {mse_r3_src.mean().item():.4e} \n"
            # f"MSE char {MSE_char.mean().item():.4e} \n"
            # f"MSE period {MSE_period.mean().item():.4e} \n"
            # f"MSE period {MSE_period_2.mean().item():.4e} \n"
            # f"Loss on pressure source function {MSE_src.item():.4e} \n"
        )

        plot_start_time = time.time()
        for check_x_point in [110, 510, 910, 1010, 1110, 1210, 1510]:
            # test.solver.plot_pinn_result_against_kwave_local(pinn=pinn, step=i, time_sampling_ratio=time_sampling_ratio, t_sampling_min=t_min, t_sampling_max=t_max, check_x_point=check_x_point, save_path=figure_folder_path/f"{test_name}/step_{i}_x_{check_x_point}_lr_{load_lr}_{new_lr}_bs_{N_sample_s}.png")
            test.solver.plot_pinn_result_against_kwave_local(pinn=pinn, step=i, time_sampling_ratio=time_sampling_ratio, t_sampling_min=t_min, t_sampling_max=t_max, check_x_point=check_x_point, save_path=figure_folder_path/f"{test_name}/step_{i}_x_{check_x_point}_lambda_{lambda_values.lambda_r}.png")
        plot_time = time.time() - plot_start_time

        test.save_checkpoint(pinn, optimiser, i, start_time, end_time, path=save_model_folder_path/f"{test_name}/step_{i}.pt")

        # torch.save({
        #     'step': i, 
        #     'mse_s_history': mse_s_history,
        #     'mse_u_history': mse_u_history,
        #     'mse_rho_history': mse_rho_history,
        #     'mse_p_history': mse_p_history,
        #     # 'mse_r1_history': mse_r1_history,
        #     # 'mse_r2_history': mse_r2_history,
        #     # 'mse_r3_history': mse_r3_history,
        #     'mse_r_history': mse_r_history,
        #     'rel_u_history': rel_u_history, 
        #     'rel_rho_history': rel_rho_history,
        #     'rel_p_history': rel_p_history,
        # }, save_mse_folder_path/f'{test_name}/step_{i}.pt')


print("finished training process. ")