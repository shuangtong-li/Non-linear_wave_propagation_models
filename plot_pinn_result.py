import torch
import numpy as np

from PINN_1d import *

# torch.manual_seed(123)
# np.random.seed(123)

step = 500000
model = 'FFE'

test = PINNTrainer()
pinn, optimiser, i = test.load_pinn(load_path=f"checkpoint/model/checkpoint_{step}.pt", model=model)
# pinn, optimiser, i = test.load_pinn(load_path=f"checkpoint/{model}/Nt_{test.params.Nt}_Nx_{test.params.Nx}/step_{step}.pt", model=model)
# pinn, optimiser, i = test.load_pinn(load_path=f"checkpoint/test/step_{start_step}_{end_step}_lambda_PDE_{lambda_PDE}_lambda_PDE_src_{lambda_PDE_src}.pt")
# pinn, optimiser, i = test.load_pinn(end_point=20000)/

check_t_point = 10000
# test.plot_3d_pinn_result(pinn)

for check_x_point in [10, 210, 510, 710, 1010, 1510]:
    # test.solver.plot_pinn_result_at_fixed_x_against_exact_solution(pinn=pinn, step=i, check_x_point=check_x_point, check_t_point=check_t_point, plot_options=PlotOptions(),  save=True, save_path=f'figures/1d_linear_homo/{model}/Nt_{test.params.Nt}_Nx_{test.params.Nx}/step_{i}_x_{check_x_point}.png')
    save_path = f'figures/1d_linear_homo/{model}/compare_kwave/step_{i}_x_{check_x_point}.png'
    test.solver.plot_pinn_result_at_fixed_x_against_kwave(pinn=pinn, step=i, check_x_point=check_x_point, save=False, save_path=None)
