import torch

from PINN_1d import *
from utils import get_path, create_path, plot_relative_error
from params import *

step = 1000000
lr = 3e-4
N_sample_s = 4096

# lambda_values = test_6()
# test_name = lambda_values.test_name
# lambda_r1 = lambda_values.lambda_r1
# lambda_r2 = lambda_values.lambda_r2
# lambda_r3 = lambda_values.lambda_r3

params = LinearHomo1D()
# params = NonlinearHomo1D()
test = PINNTrainer(params)
config, folder_path = get_path(params=test.params)

model_type = config["model_type"]
wave_type = config["wave_type"]
figure_folder_path = folder_path["figure"]
load_mse_folder_path = folder_path["load_mse"]
time_sampling_ratio = config["time_sampling_ratio"]

assert wave_type == f"LW_{test.params.num_cycles}"

create_path(figure_folder_path/'relative_error')

if torch.cuda.is_available():
    torch.cuda.synchronize()

rel_u_history, rel_rho_history, rel_p_history = test.load_relative_error(load_mse_folder_path/f"supervised_learning/step_{step}_lr_{lr}_bs_{N_sample_s}_scale_{round(test.solver.u_scale,2)}_{round(test.solver.rho_scale,2)}_{round(test.solver.p_scale,2)}.pt")
# rel_u_history, rel_rho_history, rel_p_history = test.load_relative_error(load_mse_folder_path/f"supervised_learning/step_{step}.pt")

save_path = figure_folder_path/f"relative_error/step_{step}_lr_{lr}_bs_{N_sample_s}_scale_{round(test.solver.u_scale,2)}_{round(test.solver.rho_scale,2)}_{round(test.solver.p_scale,2)}.png"
plot_relative_error(rel_u_history, rel_rho_history, rel_p_history, lr=lr, batch_size=N_sample_s, save_path=save_path)

