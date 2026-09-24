import torch

from PINN_1d import *
from utils import *
from params import *

step = 2_000_000
N_sample_s = 2048

## optional: 
# lambda_r1, lambda_r2, lambda_r3 = 1e-17, 1e-16, 1e-13
# lambda_r1, lambda_r2, lambda_r3 = 1e-16, 1e-15, 1e-12
# lambda_r1, lambda_r2, lambda_r3 = 1e-15, 1e-14, 1e-11

phase_pro = 1
t_min_start_point = 2500
t_max_start_point = 3000
t_min_end_point = 2500
t_max_end_point = 10000
test_name = f"lambda_{lambda_r1}_{lambda_r2}_{lambda_r3}_phase_{phase_pro}_t_{t_min_start_point}_{t_max_start_point}_{t_min_end_point}_{t_max_end_point}"


params = BonA_0()
# params = BonA_2()
# params = BonA_4()
# params = BonA_6()
# params = BonA_8()
# params = BonA_10()

test = PINNTrainer(params)
config, folder_path = get_path(params=test.params)

model_type = config["model_type"]
pde_formulation = config["pde_formulation"]
figure_folder_path = folder_path["figure"]
load_mse_folder_path = folder_path["load_mse"]
time_sampling_ratio = 0.3

create_path(figure_folder_path/f'relative_error')
create_path(figure_folder_path/f'mse_r1_r2_r3')
create_path(figure_folder_path/f'mse_u_rho_p')

assert pde_formulation == "first_order"
print('model_type:', model_type)
print('BonA:', params.BonA)

if torch.cuda.is_available():
    torch.cuda.synchronize()


load_path = load_mse_folder_path/f"{pde_formulation}/{test_name}/step_{step}.pt"
mse_s_history, mse_u_history, mse_rho_history, mse_p_history, rel_u_history, rel_rho_history, rel_p_history, mse_r1_history, mse_r2_history, mse_r3_history = test.load_PDE_first_order_loss(load_path)


save_path_1 = figure_folder_path/f"relative_error/{test_name}.png"
save_path_2 = figure_folder_path/f"mse_u_rho_p/{test_name}.png"
save_path_3 = figure_folder_path/f"mse_r1_r2_r3/{test_name}.png"

for log in ["log"]:
# for log in [None, "log"]:
    plot_relative_error_p(rel_p_history, batch_size=N_sample_s, log=log, save_path=save_path_1)
    plot_mse_u_rho_p(mse_u_history, mse_rho_history, mse_p_history, batch_size=N_sample_s, log=log, save_path=save_path_2)
    plot_mse_r1_r2_r3(mse_r1_history, mse_r2_history, mse_r3_history, batch_size=N_sample_s, log=log, save_path=save_path_3)
