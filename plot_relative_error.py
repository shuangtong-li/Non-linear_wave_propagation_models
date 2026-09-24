import torch

from PINN_1d import *
from utils import *
from params import *

step = 1_000_000
# lr = 1e-3
N_sample_s = 2048

# lambda_values = test_6()
# test_name = lambda_values.test_name
# lambda_r1 = lambda_values.lambda_r1
# lambda_r2 = lambda_values.lambda_r2
# lambda_r3 = lambda_values.lambda_r3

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

create_path(figure_folder_path/'relative_error')
create_path(figure_folder_path/'training_curve')
create_path(figure_folder_path/'mean_square_error')

print('model_type:', model_type)
print('BonA:', params.BonA)

assert pde_formulation == "supervised_learning"

if torch.cuda.is_available():
    torch.cuda.synchronize()

load_path = load_mse_folder_path/f"supervised_learning/step_{step}.pt"
# load_path = load_mse_folder_path/f"supervised_learning/step_{step}_lr_{lr}_amsgrad_bs_{N_sample_s}.pt"
mse_s_test_history, mse_u_test_history, mse_rho_test_history, mse_p_test_history, mse_s_val_history, mse_u_val_history, mse_rho_val_history, mse_p_val_history, rel_u_test_history, rel_rho_test_history, rel_p_test_history, rel_u_val_history, rel_rho_val_history, rel_p_val_history, mse_r1_history, mse_r2_history, mse_r3_history, mse_r_history = test.load_full_loss(load_path)


save_path_1 = figure_folder_path/f"relative_error/step_{step}.png"
save_path_2 = figure_folder_path/f"training_curve/step_{step}.png"
save_path_3 = figure_folder_path/f"mean_square_error/step_{step}.png"

# save_path_1 = figure_folder_path/f"relative_error/step_{step}_lr_{lr}_amsgrad_bs_{N_sample_s}.png"
# save_path_2 = figure_folder_path/f"training_curve/step_{step}_lr_{lr}_amsgrad_bs_{N_sample_s}.png"
# save_path_3 = figure_folder_path/f"mean_square_error/step_{step}_lr_{lr}_amsgrad_bs_{N_sample_s}.png"

# for log in [None, "log"]:
for log in ["log"]:
    plot_relative_error(rel_u_test_history, rel_rho_test_history, rel_p_test_history, batch_size=N_sample_s, log=log, save_path=save_path_1)
    plot_training_curve(mse_s_test_history, mse_s_val_history, batch_size=N_sample_s, log=log, save_path=save_path_2)
    plot_mse_u_rho_p(mse_u_test_history, mse_rho_test_history, mse_p_test_history, batch_size=N_sample_s, log=log, save_path=save_path_3)
