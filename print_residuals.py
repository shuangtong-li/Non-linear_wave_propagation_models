import torch
import numpy as np

from PINN_1d import *

torch.manual_seed(123)
np.random.seed(123)

end_point = 500000

N_sample_pde = 2048
N_sample_s = 2048
N_sample_src = 2028
N_sample_char = 2048
N_sample_period = 2048

check_t_point = 20000

test = PINNTrainer()
# pinn, optimiser, start_step = test.load_pinn(load_path=f"checkpoint/FFE/step_{end_point}.pt", model='FFE')
pinn, optimiser, start_step = test.load_pinn(load_path=f"checkpoint/model/checkpoint_{end_point}.pt", model='FFE')

t_min = 0.8 * test.params.t_end
t_max = test.params.t_end
x_min = 20 * test.params.dx
x_max = test.params.x_end

MSE_S, loss_u, loss_rho, loss_p = test.compute_boundary_loss(pinn, N_sample_s)
mse_r1, mse_r2, mse_r3 = test.compute_physical_loss(pinn, N_sample_pde, x_min=x_min, x_max=x_max, t_min=t_min, t_max=t_max)
mse_r1_src, mse_r2_src, mse_r3_src = test.compute_physical_loss_at_source(pinn, N_sample_src, t_min=t_min, t_max=t_max)
mse_r = test.compute_single_first_order_pde_residual(pinn, N_sample_pde, x_min=x_min, x_max=x_max, t_min=t_min, t_max=t_max)
mse_r_src = test.compute_single_first_order_pde_residual_at_source(pinn, N_sample_src, t_min=t_min, t_max=t_max)
MSE_char, MSE_char_u, MSE_char_rho, MSE_char_p = test.compute_characteristic_loss(pinn, N_sample_char, x_min=x_min, x_max=x_max, t_min=t_min, t_max=t_max)
MSE_period, MSE_period_u, MSE_period_rho, MSE_period_p = test.compute_periodicity_loss(pinn, N_sample_period, x_min=x_min, x_max=x_max, t_min=t_min, t_max=t_max)
MSE_src = test.compute_source_pressure_loss(pinn, N_sample_src, t_min=t_min, t_max=t_max)

if torch.cuda.is_available():
    torch.cuda.synchronize()

print(
    f"Step {end_point:5d} | "
    f"Loss on u {loss_u.item():.4e} | "
    f"Loss on rho {loss_rho.item():.4e} | "
    f"Loss on p {loss_p.item():.4e} \n"
    f"MSE r1 {mse_r1.mean().item():.4e} | "
    f"MSE r2 {mse_r2.mean().item():.4e} | "
    f"MSE r3 {mse_r3.mean().item():.4e} \n"
    f"MSE r {mse_r.mean().item():.4e} | "
    f"MSE r_src {mse_r_src.mean().item():.4e} \n"
    f"MSE char {MSE_char.mean().item():.4e} \n"
    f"MSE period {MSE_period.mean().item():.4e} \n"
    f"Loss on pressure source function {MSE_src.item():.4e} \n"
    f"MSE r1_src {mse_r1_src.mean().item():.4e} | "
    f"MSE r2_src {mse_r2_src.mean().item():.4e} | "
    f"MSE r3_src {mse_r3_src.mean().item():.4e}"
)

print("finished training process.")