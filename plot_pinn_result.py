from PINN_1d import *
from utils import get_path, create_path
from first_order_setting import *

step = 110000

lambda_values = test_6()
test_name = lambda_values.test_name

test = PINNTrainer()
# config, folder_path = get_path(params=test.params)
config, folder_path = get_path(params=test.params)

model_type = config["model_type"]
figure_folder_path = folder_path["figure"]
load_folder_path = folder_path["load"]
time_sampling_ratio = config["time_sampling_ratio"]

pde_formulation = "first_order_u_p"

save_figure_folder_path = figure_folder_path/f"{pde_formulation}/{test_name}"
create_path(save_figure_folder_path)

# load_path = load_folder_path/f"supervised_learning/step_{step}.pt"
load_path = load_folder_path/f"{pde_formulation}/{test_name}/step_{step}.pt"
pinn, optimiser, i = test.load_pinn(load_path=load_path, model=model_type)

t_sampling_min = 5000*test.params.dt
t_sampling_max = 5200*test.params.dt
for check_x_point in [10, 110, 510, 910, 1010, 1110, 1210, 1510]:
    save_path = save_figure_folder_path/f"step_{i}_x_{check_x_point}.png"
    test.solver.plot_pinn_result_against_kwave_local(pinn=pinn, step=i, time_sampling_ratio=time_sampling_ratio, t_sampling_min=t_sampling_min, t_sampling_max=t_sampling_max, check_x_point=check_x_point, two_equations=True, save_path=save_path)

# for check_t_point in [1000, 3000, 5000, 5500, 6000, 7000, 10000]:
#     save_path = figure_folder_path/f"step_{i}_t_{check_t_point}.png"
#     test.solver.plot_pinn_result_against_kwave_local_fixed_t(pinn=pinn, step=i, check_t_point=check_t_point, save_path=save_path)
