import torch
from PINN_1d import *

test = PINNTrainer()
start_step = 100000
end_step = 200000
lambda_PDE = 1e-16
lambda_PDE_src = 1e-18

if torch.cuda.is_available():
    torch.cuda.synchronize()

mse_s_history, mse_pde_history, mse_pde_src_history = test.load_mse(load_path=f"data_mse/FFE/FFE_loss_checkpoint_{start_step}.pt")
mse_s_history_pde, mse_pde_history_pde, mse_pde_src_history_pde = test.load_mse(load_path=f"data_mse/FFE/FFE_loss_checkpoint_{end_step}_lambda_PDE_{lambda_PDE}_lambda_PDE_src_{lambda_PDE_src}.pt")

mse_s_history.extend(mse_s_history_pde)
mse_pde_history.extend(mse_pde_history_pde)
mse_pde_src_history.extend(mse_pde_src_history_pde)

test.plot_loss_epoch(mse_s_history, mse_pde_history, mse_pde_src_history, end_step, axvline=True, save=True, label='mse', save_path=f"figures/1d_linear_homo/FFE/mse_result_step_{end_step}_lambda_PDE_{lambda_PDE}_lambda_PDE_src_{lambda_PDE_src}.png")