import torch
import numpy as np

from PINN_1d import *

torch.manual_seed(123)
np.random.seed(123)

test = PINNTrainer()

scale_value = 10
N_x = int(test.params.Nx * scale_value)
N_t = int(test.params.Nt * scale_value)
          
for x_value in [i * test.params.dx for i in [10, 510, 1010, 1510]]:
    test.gen_compare_residual(N_x, N_t, x_value)