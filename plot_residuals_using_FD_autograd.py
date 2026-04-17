import torch
import numpy as np

from PINN_1d import *

torch.manual_seed(123)
np.random.seed(123)

test = PINNTrainer()
model = 'SIREN'
load_path='checkpoint/SIREN/step_100000.pt'

# model = 'FFE'
# load_path='checkpoint/model/checkpoint_500000.pt'

scale_value = 1
N_x = int(test.params.Nx * scale_value)
N_t = int(test.params.Nt * scale_value)


for x_point in [10, 510, 1010, 1510]:
    # test.compare_residual_all(x_point)
    test.compare_residual_autograd_fd_for_pinn(N_x, N_t, x_point, load_path=load_path, model=model)
    test.compare_residual_kwave_autograd(x_point, load_path=load_path, model=model)