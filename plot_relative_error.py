import torch

from PINN_1d import *
from utils import get_path, create_path, plot_relative_error

step = 100000

# lambda_values = test_6()
# test_name = lambda_values.test_name
# lambda_r1 = lambda_values.lambda_r1
# lambda_r2 = lambda_values.lambda_r2
# lambda_r3 = lambda_values.lambda_r3

test = PINNTrainer()
config, folder_path = get_path(params=test.params)

model_type = config["model_type"]
figure_folder_path = folder_path["figure"]
mse_folder_path = folder_path["mse"]
time_sampling_ratio = config["time_sampling_ratio"]

create_path(figure_folder_path/'relative_error')

if torch.cuda.is_available():
    torch.cuda.synchronize()

rel_u_history, rel_rho_history, rel_p_history = test.load_relative_error(mse_folder_path/f"step_{step}.pt")

save_path = figure_folder_path/f"relative_error/step_{step}.png"
plot_relative_error(rel_u_history, rel_rho_history, rel_p_history, save_path=save_path)

