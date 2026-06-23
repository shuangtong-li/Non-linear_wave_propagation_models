import torch
import numpy as np
import time

from first_order_setting import *
from PINN_1d import *
from params import LinearHomo1D, NonlinearHomo1D
from utils import get_path_test

random_seed_name = 123
torch.manual_seed(random_seed_name)
np.random.seed(random_seed_name)

N_sample_pde = 32
N_sample_s = 2048

# PDE loss for k-wave: r1 1e12  r2 1e11  r3 1e8
# PDE loss for k-wave at src: r1 1e13 r2 1e14 r3 1e8
# boundary loss: 1e-3

lambda_values = test_6()
test_name = lambda_values.test_name
lambda_r1 = lambda_values.lambda_r1
lambda_r2 = lambda_values.lambda_r2
# lambda_r3 = lambda_values.lambda_r3

phase_pro = lambda_values.phase_pro
t_min_start_point = lambda_values.t_min_start_point
t_max_start_point = lambda_values.t_max_start_point
t_min_end_point = lambda_values.t_min_end_point
t_max_end_point = lambda_values.t_max_end_point

steps = lambda_values.steps
interval = 10000

# steps = 100001
# interval = 20000
# steps = 2
# interval = 1

test = PINNTrainer(LinearHomo1D())
config, folder_path = get_path_test(params=test.params, test_name=test_name)

model_type = config["model_type"]
pde_formulation = config["pde_formulation"]
time_sampling_ratio = config["time_sampling_ratio"]

assert pde_formulation == "first_order_u_p"

figure_folder_path = folder_path["figure"]
load_folder_path = folder_path["load"]
save_folder_path = folder_path["save"]
# mse_folder_path = folder_path["mse"]

load_point = 100000
load_path = load_folder_path/f"supervised_learning/step_{load_point}.pt"
# load_path = load_folder_path/f"test_7/step_{load_point}_lambda_{lambda_r}.pt"
pinn, optimiser, start_step = test.load_pinn(load_path=load_path, model=model_type)
final_step = steps+start_step

# mse_s_history = loss_checkpoint['mse_s_history']
# mse_r1_history = loss_checkpoint['mse_r1_history']
# mse_r2_history = loss_checkpoint['mse_r2_history']
# mse_r3_history = loss_checkpoint['mse_r3_history']
# mse_r1_src_history = loss_checkpoint['mse_r1_src_history']
# mse_r2_src_history = loss_checkpoint['mse_r2_src_history']
# mse_r3_src_history = loss_checkpoint['mse_r3_src_history']

if torch.cuda.is_available():
    torch.cuda.synchronize()

check_t_point = 10000

x_min = 0.0
x_max = test.params.x_end

t_min_start = t_min_start_point * test.params.dt
t_max_start = t_max_start_point * test.params.dt
t_min_end = t_min_end_point * test.params.dt
t_max_end = t_max_end_point * test.params.dt

for check_x_point in [110, 510, 910, 1010, 1110, 1210, 1510]:
    test.solver.plot_pinn_result_against_kwave_local(pinn=pinn, step=start_step, time_sampling_ratio=time_sampling_ratio, check_x_point=check_x_point, save_path=figure_folder_path/f"step_{start_step}_x_{check_x_point}.png")
                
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
    MSE_S, loss_u, loss_rho, loss_p = test.compute_boundary_loss(pinn, N_sample_s, time_sampling_ratio)

    '''PDE loss (two equations)'''
    mse_r1, mse_r2 = test.compute_physical_loss_linear_homo_u_p(pinn, N_sample_pde, x_min=x_min, x_max=x_max, t_min=t_min, t_max=t_max)
    MSE_PDE = mse_r1*lambda_r1 + mse_r2*lambda_r2

    loss = MSE_S + MSE_PDE
    loss.backward()
    optimiser.step()
    
    # mse_s_history.append(loss.item())
    # mse_r1_history.append(mse_r1.item())
    # mse_r2_history.append(mse_r2.item())
    # mse_r3_history.append(mse_r3.item())
    # mse_r1_src_history.append(mse_r1_src.item())
    # mse_r2_src_history.append(mse_r2_src.item())
    # mse_r3_src_history.append(mse_r3_src.item())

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
            f"MSE r1 {mse_r1.mean().item():.4e} | "
            f"MSE r2 {mse_r2.mean().item():.4e} | "
            # f"MSE r3 {mse_r3.mean().item():.4e} \n"
        )

        plot_start_time = time.time()
        for check_x_point in [110, 510, 910, 1010, 1110, 1210, 1510]:
            save_path = figure_folder_path/f"step_{i}_x_{check_x_point}.png"
            test.solver.plot_pinn_result_against_kwave_local(pinn=pinn, step=i, time_sampling_ratio=time_sampling_ratio, t_sampling_min=t_min, t_sampling_max=t_max, check_x_point=check_x_point, two_equations=True, save_path=save_path)
        plot_time = time.time() - plot_start_time

        test.save_checkpoint(pinn, optimiser, i, start_time, end_time, path=save_folder_path/f"step_{i}.pt")

print("finished training process. ")