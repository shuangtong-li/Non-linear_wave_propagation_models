from PINN_1d import *

end_point = 500000

test = PINNTrainer()
# pinn, optimiser, step = test.load_pinn(load_path=f"checkpoint/FFE/step_{end_point}.pt")
pinn, optimiser, step = test.load_pinn(end_point=end_point)

# for y_scale in [8]:
#     y_limit = 10**y_scale
#     for x_point in [10, 210, 510, 710, 1010, 1210, 1510]: 
#         r1_ph, r2_ph, r3_ph, t_physics = test.calculate_residuals_at_x(pinn=pinn, N_t=10000, x_value=round((x_point-1)*test.params.dx, 15))
#         test.plot_residuals_at_x(step, r1_ph, r2_ph, r3_ph, t_physics, x_point, y_limit=y_limit, save_path=f"figures/1d_linear_homo/FFE_residuals/residuals_step_{step}_x_{x_point}_y_scale{y_scale}.png")

for y_scale in [8, 9, 10, 11, 12, 13]:
    y_limit = 10**y_scale
    for x_point in [10, 210, 510, 710, 1010, 1210, 1510]: 
        r1_ph, r2_ph, r3_ph, t_physics = test.calculate_residuals_at_x(pinn=pinn, N_t=10000, x_value=round((x_point-1)*test.params.dx, 15))
        test.plot_mse_at_x(step, r1_ph, r2_ph, r3_ph, t_physics, x_point, y_limit=y_limit, save_path=f"figures/1d_linear_homo/FFE_residuals/mse_step_{step}_x_{x_point}_y_scale{y_scale}.png")
