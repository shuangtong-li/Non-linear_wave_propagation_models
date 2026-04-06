from PINN_1d import *

step = 100000

test = PINNTrainer()
pinn, optimiser, i = test.load_pinn(load_path=f"checkpoint/FFE/step_{step}.pt")

check_x_point = 10
check_t_point = 20000
test.solver.plot_source_point(pinn=pinn, step=i, check_t_point=check_t_point, save=True, save_path=f'figures/1d_linear_homo/FFE/source_step_{i}.png')