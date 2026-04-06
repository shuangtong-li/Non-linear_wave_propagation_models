from PINN_1d import *

end_point = 500000

test = PINNTrainer()
# pinn, optimiser, step = test.load_pinn(load_path=f"checkpoint/FFE/step_{end_point}.pt")
pinn, optimiser, step = test.load_pinn(end_point=end_point)

for x_point in [10, 210, 510, 710, 1010, 1210, 1510]: 
    r1_ph, r2_ph, r3_ph, t_physics = test.calculate_residuals(pinn=pinn, N_t=10000, x_value=round((x_point-1)*test.params.dx, 6))
    test.plot_residuals_at_x(step, r1_ph, r2_ph, r3_ph, t_physics, x_point, save_path=f"figures/1d_linear_homo/FFE_residuals/residuals_step_{step}_x_{x_point}.png")
