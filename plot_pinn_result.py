import torch
import numpy as np
from pathlib import Path

from PINN_1d import *

# torch.manual_seed(123)
# np.random.seed(123)

step = 100000
model = 'FFE'

test = PINNTrainer()
pinn, optimiser, i = test.load_pinn(load_path=f"checkpoint/{model}/Nt_{test.params.Nt}_Nx_{test.params.Nx}/step_{step}.pt", model=model)

figure_folder_path = Path(f'figures/1d_linear_homo/{model}/Nt_{test.params.Nt}_Nx_{test.params.Nx}')
check_folder_path = Path(f"checkpoint/{model}/Nt_{test.params.Nt}_Nx_{test.params.Nx}")
mse_folder_path = Path(f'data_mse/{model}/Nt_{test.params.Nt}_Nx_{test.params.Nx}')

figure_folder_path.mkdir(parents=True, exist_ok=True)
check_folder_path.mkdir(parents=True, exist_ok=True)
mse_folder_path.mkdir(parents=True, exist_ok=True)

for check_x_point in [10, 110, 210, 510, 1010, 1510]:
    save_path = f'figures/1d_linear_homo/{model}/Nt_{test.params.Nt}_Nx_{test.params.Nx}/step_{i}_x_{check_x_point}.png'
    test.solver.plot_pinn_result_against_kwave_local_at_fixed_x(pinn=pinn, step=i, check_x_point=check_x_point, save_path=save_path)
