import torch
import numpy as np

from PINN_1d import *

torch.manual_seed(123)
np.random.seed(123)

start_step = 20000
end_step = 40000

lambda_PDE = 1e-16
lambda_PDE_src = 1e-18

test = PINNTrainer()
# pinn, optimiser, i = test.load_pinn(load_path=f"checkpoint/test/step_{start_step}_{end_step}_lambda_PDE_{lambda_PDE}_lambda_PDE_src_{lambda_PDE_src}.pt")
pinn, optimiser, i = test.load_pinn(end_point=20000)

check_t_point = 20000
for check_x_point in [10, 510, 1010, 1510]:
    test.solver.plot_pinn_result_at_t(pinn=pinn, step=i, check_x_point=check_x_point, check_t_point=check_t_point, save=True, save_path=f'figures/1d_linear_homo/step_500000/step_{start_step}_{i}_x_{check_x_point}_lambda_PDE_{lambda_PDE}_lambda_PDE_src_{lambda_PDE_src}.png')
    # test.solver.plot_pinn_result_at_t(pinn=pinn, step=i, check_x_point=check_x_point, check_t_point=check_t_point, save=False, save_path=f'figures/1d_linear_homo/step_500000/step_{i}_x_{check_x_point}.png')
# test.solver.plot_pinn_result_at_x(pinn=pinn, step=i, check_x_point=check_x_point, save=True, save_path=f'figures/1d_linear_homo/step_500000/step_{i}_x_{check_x_point}.png')
# test.solver.plot_model_result(pinn=pinn, step=i)
