import numpy as np
from PINN_1d import *

test = PINNTrainer()
# model = 'SIREN'
# load_path=f'checkpoint/SIREN/Nt_{test.params.Nt}_Nx_{test.params.Nx}/step_500000.pt'

model = 'FFE'
load_path='checkpoint/model/checkpoint_500000.pt'

scale_value = 1
N_x = int(test.params.Nx * scale_value)
N_t = int(test.params.Nt * scale_value)


for x_point in np.arange(10, 1511, 100):
    # test.compare_residual_all(x_point)
    # test.compare_residual_autograd_fd_for_pinn(N_x, N_t, x_point, load_path=load_path, model=model)
    test.compare_residual_kwave_autograd(x_point, load_path=load_path, model=model)
    test.print_boundary_loss_at_x(x_point, load_path=load_path, model=model)