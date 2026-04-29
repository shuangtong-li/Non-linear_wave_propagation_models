import numpy as np
from PINN_1d import *
from params import LinearHomo1D

test = PINNTrainer(LinearHomo1D())
# model = 'SIREN'
# load_path=f'checkpoint/SIREN/Nt_{test.params.Nt}_Nx_{test.params.Nx}/step_500000.pt'

# model = 'FFE'
# load_path=f'checkpoint/FFE/Nt_{test.params.Nt}_Nx_{test.params.Nx}/step_50000.pt'
# load_path= f'checkpoint/model/checkpoint_500000.pt'
# pinn, _, i = test.load_pinn(start_point=None, load_path=load_path, model=model)

# scale_value = 1
# N_x = int(test.params.Nx * scale_value)
# N_t = int(test.params.Nt * scale_value)


# for x_point in np.arange(10, 1011, 100):
    # test.compare_residual_all(x_point)
    # test.compare_residual_autograd_fd_for_pinn(N_x, N_t, x_point, load_path=load_path, model=model)
    # test.compare_residual_kwave_autograd(x_point, load_path=load_path, model=model)
# test.print_boundary_loss_at_x(x_point, load_path=load_path, model=model)

test.calculate_residuals_FD_kwave_random(N_sample=50000, x_min=20, x_max=1519, t_min=8000, t_max=9999)
# test.calculate_residuals_FD_kwave_simplified_pde_random(N_sample=50000, x_min=20, x_max=1519, t_min=7000, t_max=9999)