import torch
from PINN_1d import *
from lambda_values import LambdaOptions
import matplotlib.pyplot as plt

test = PINNTrainer()
model = 'FFE'

step = 100000

if torch.cuda.is_available():
    torch.cuda.synchronize()

load_path=f"data_mse/{model}/{model}_loss_checkpoint_{step}.pt"
loss_checkpoint = torch.load(load_path, map_location=torch.device('cpu'))

print(loss_checkpoint.keys())

mse_s_history = loss_checkpoint['mse_s_history']
mse_pde_history = loss_checkpoint['mse_pde_history']
mse_pde_src_history = loss_checkpoint['mse_pde_src_history']
mse_s_history = loss_checkpoint['mse_s_history']
mse_pde_history = loss_checkpoint['mse_pde_history']
mse_pde_src_history = loss_checkpoint['mse_pde_src_history']
r1_ph_history = loss_checkpoint['r1_ph_history']
r2_ph_history = loss_checkpoint['r2_ph_history']
r3_ph_history = loss_checkpoint['r3_ph_history']
r1_src_history = loss_checkpoint['r1_src_history']
r2_src_history = loss_checkpoint['r2_src_history']
r3_src_history = loss_checkpoint['r3_src_history']

lambda_values = LambdaOptions()
lambda_r1 = lambda_values.lambda_r1
lambda_r2 = lambda_values.lambda_r2
lambda_r3 = lambda_values.lambda_r3
lambda_r1_src = lambda_values.lambda_r1_src
lambda_r2_src = lambda_values.lambda_r2_src
lambda_r3_src = lambda_values.lambda_r3_src

mse_r1_scaled = [x**2 * lambda_r1 for x in r1_ph_history]
mse_r2_scaled = [x**2 * lambda_r2 for x in r2_ph_history]
mse_r3_scaled = [x**2 * lambda_r3 for x in r3_ph_history]

mse_r1_src_scaled = [x**2 * lambda_r1_src for x in r1_src_history]
mse_r2_src_scaled = [x**2 * lambda_r2_src for x in r2_src_history]
mse_r3_src_scaled = [x**2 * lambda_r3_src for x in r3_src_history]

# mse_s_history, mse_pde_history, mse_pde_src_history, r1_ph_history, r2_ph_history, r3_ph_history, r1_src_history, r2_src_history, r3_src_history = test.load_full_residuals(load_path=f"data_mse/{model}/{model}_loss_checkpoint_{step}.pt")
# mse_s_history_pde, mse_pde_history_pde, mse_pde_src_history_pde = test.load_mse(load_path=f"data_mse/{model}/{model}_loss_checkpoint_{end_step}_lambda_PDE_{lambda_PDE}_lambda_PDE_src_{lambda_PDE_src}.pt")

# mse_s_history.extend(mse_s_history_pde)
# mse_pde_history.extend(mse_pde_history_pde)
# mse_pde_src_history.extend(mse_pde_src_history_pde)

save_path = f"figures/1d_linear_homo/{model}/mse_result_step_{step}.png"
save_path = None
test.plot_loss_epoch(mse_s_history, mse_r1_scaled, mse_r2_scaled, mse_r3_scaled, mse_r1_src_scaled, mse_r2_src_scaled, mse_r3_src_scaled, step, save_path=save_path)

