import torch

from PINN_1d import *
from utils import *
from params import *

step = 200_000
N_sample_pde = 2048

phase_pro = 1
# t_min = 0
# t_max_start_point = 0
t_max_end_point = 2000
test_name = f"t_max_{t_max_end_point}_phase_{phase_pro}"
# lambda_r = 1e-8
# t_max_end_point = 10000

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

create_path(figure_folder_path/f'{test_name}/relative_error')
# create_path(figure_folder_path/f'{test_name}/training_curve')
create_path(figure_folder_path/f'{test_name}/mean_square_error')

assert pde_formulation == "second_order_src"
print('model_type:', model_type)
print('BonA:', params.BonA)

if torch.cuda.is_available():
    torch.cuda.synchronize()


load_path = load_mse_folder_path/f"{pde_formulation}/{test_name}/step_{step}.pt"
mse_r_history, mse_r_src_history = test.load_PDE_second_order_src_loss(load_path)


# save_path_1 = figure_folder_path/f"{test_name}/relative_error/step_{step}.png"
# save_path_2 = figure_folder_path/f"{test_name}/training_curve/step_{step}.png"
save_path_3 = figure_folder_path/f"{test_name}/mean_square_error/step_{step}.png"

for log in ["log"]:
# for log in [None, "log"]:
    plot_mse_r_src(mse_r_history, mse_r_src_history, batch_size=N_sample_pde, log=log, save_path=save_path_3)
