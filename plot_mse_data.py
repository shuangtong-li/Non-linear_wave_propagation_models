import torch
from first_order_setting import *

from PINN_1d import *
from utils import get_path, create_path, plot_training_curve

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

create_path(figure_folder_path/'mse')

if torch.cuda.is_available():
    torch.cuda.synchronize()

mse_s_history, mse_r1_history, mse_r2_history, mse_r3_history = test.load_mse(mse_folder_path/f"step_{step}.pt")

# lambda_values = LambdaOptions()
# lambda_r1 = lambda_values.lambda_r1
# lambda_r2 = lambda_values.lambda_r2
# lambda_r3 = lambda_values.lambda_r3
lambda_r1 = 1e-16
lambda_r2 = 1e-16
lambda_r3 = 1e-13

mse_r1_scaled = [x * lambda_r1 for x in mse_r1_history]
mse_r2_scaled = [x * lambda_r2 for x in mse_r2_history]
mse_r3_scaled = [x * lambda_r3 for x in mse_r3_history]

# mse_s_history.extend(mse_s_history_pde)
# mse_pde_history.extend(mse_pde_history_pde)
# mse_pde_src_history.extend(mse_pde_src_history_pde)

print(type(mse_s_history))
print(type(mse_r1_history))

save_path = figure_folder_path/f"mse/step_{step}_lambda_{lambda_r1}_{lambda_r2}_{lambda_r3}.png"
plot_training_curve(mse_s_history, mse_r1_scaled, mse_r2_scaled, mse_r3_scaled, save_path=save_path)

