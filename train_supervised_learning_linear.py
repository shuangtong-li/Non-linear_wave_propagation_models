import torch
import numpy as np
import time

from PINN_1d import *
from utils import *
from params import BonA_0

torch.manual_seed(123)
np.random.seed(123)

params = BonA_0()
test = PINNTrainer(params)


'''setting the path to load/save'''
config, folder_path = get_path(params=test.params, index=0)

model_type = config["model_type"]
pde_formulation = config["pde_formulation"]
time_sampling_ratio = 0.3

assert params.BonA == 0
assert pde_formulation == "supervised_learning"
print(f'model_type: {model_type}')
print(f'params.BonA: {params.BonA}')


'''neural network settings'''
steps = 1_000_001
interval = 100_000

steps = 1001
interval = 1000

lr = 1e-3 if model_type == 'FFE' else 1e-4
N_sample_pde = 2048
N_sample_s = 2048

hidden_number = 256
layers_number = 10
pinn, optimiser = test.get_pinn(model=model_type, lr=1e-3, hidden=hidden_number, layers=layers_number)


'''create path'''
figure_folder_path = folder_path["figure"]
save_model_folder_path = folder_path["save_model"]
save_mse_folder_path = folder_path["save_mse"]

# for path in [figure_folder_path, save_model_folder_path, save_mse_folder_path]: 
#     create_path(path)

create_path(figure_folder_path/f"hidden_{hidden_number}_num_layers_{layers_number}")


'''define validation set'''
val_ratio = 0.2
val_times = np.random.choice(
    int(params.Nt * time_sampling_ratio),
    size=int(val_ratio * params.Nt * time_sampling_ratio),
    replace=False
)
train_times = np.setdiff1d(np.arange(int(params.Nt * time_sampling_ratio)), val_times)

t_max = params.t_end * time_sampling_ratio


mse_s_test_history = [0.0] * (steps - 1)
mse_u_test_history = [0.0] * (steps - 1)
mse_rho_test_history = [0.0] * (steps - 1)
mse_p_test_history = [0.0] * (steps - 1)
rel_u_test_history = [0.0] * (steps - 1)
rel_rho_test_history = [0.0] * (steps - 1)
rel_p_test_history = [0.0] * (steps - 1)

mse_s_val_history = [0.0] * (steps - 1)
mse_u_val_history = [0.0] * (steps - 1)
mse_rho_val_history = [0.0] * (steps - 1)
mse_p_val_history = [0.0] * (steps - 1)
rel_u_val_history = [0.0] * (steps - 1)
rel_rho_val_history = [0.0] * (steps - 1)
rel_p_val_history = [0.0] * (steps - 1)

mse_r1_history = [0.0] * (steps - 1)
mse_r2_history = [0.0] * (steps - 1)
mse_r3_history = [0.0] * (steps - 1)
mse_r_history = [0.0] * (steps - 1)


if torch.cuda.is_available():
    torch.cuda.synchronize()

start_time = time.time()

# test.solver.plot_pinn_result_against_kwave_first_order(pinn=pinn, step=0, time_sampling_ratio=time_sampling_ratio, t_sampling_max=None, save_path=figure_folder_path/f'step_0.png')

for i in range(1, steps): 
    optimiser.zero_grad()

    loss_test, loss_u_test, loss_rho_test, loss_p_test, rel_u_test, rel_rho_test, rel_p_test = test.compute_boundary_loss_with_l2_test(pinn, N_sample_s, train_times)
    loss_val, loss_u_val, loss_rho_val, loss_p_val, rel_u_val, rel_rho_val, rel_p_val = test.compute_boundary_loss_with_l2_test(pinn, N_sample_s, val_times)
    mse_r1, mse_r2, mse_r3 = test.compute_linear_first_order_pde_residual(pinn, N_sample_pde, x_min=0.0, x_max=test.params.x_end, t_min=0.0, t_max=t_max)
    mse_r = test.compute_linear_second_order_pde_residual(pinn, N_sample_pde, x_min=0.0, x_max=test.params.x_end, t_min=0.0, t_max=t_max)

    idx = i-1
    mse_s_test_history[idx] = loss_test.item()
    mse_u_test_history[idx] = loss_u_test.item()
    mse_rho_test_history[idx] = loss_rho_test.item()
    mse_p_test_history[idx] = loss_p_test.item()
    rel_u_test_history[idx] = rel_u_test.item()
    rel_rho_test_history[idx] = rel_rho_test.item()
    rel_p_test_history[idx] = rel_p_test.item()

    mse_s_val_history[idx] = loss_val.item()
    mse_u_val_history[idx] = loss_u_val.item()
    mse_rho_val_history[idx] = loss_rho_val.item()
    mse_p_val_history[idx] = loss_p_val.item()
    rel_u_val_history[idx] = rel_u_val.item()
    rel_rho_val_history[idx] = rel_rho_val.item()
    rel_p_val_history[idx] = rel_p_val.item()

    mse_r1_history[idx] = mse_r1.item()
    mse_r2_history[idx] = mse_r2.item()
    mse_r3_history[idx] = mse_r3.item()
    mse_r_history[idx] = mse_r.item()

    loss_test.backward()
    # print(loss_test.item())
    optimiser.step()

    # for name, param in pinn.named_parameters():
    #     if param.grad is not None:
    #         print(
    #             f"{name}: "
    #             f"grad_norm={param.grad.detach().norm().item():.6e}"
    #         )
    #     else:
    #         print(f"{name}: gradient is None")

    if i % interval == 0:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        
        accumulated_time = time.time() - start_time
        print(
            f"Step {i:5d} | "
            f"Time used {accumulated_time:.2f} seconds \n"
            f"Total Loss {loss_test.item():.4e} \n"
            f"Loss on u {loss_u_test.item():.4e} | "
            f"Loss on rho {loss_rho_test.item():.4e} | "
            f"Loss on p {loss_p_test.item():.4e} \n"
            f"MSE r1 {mse_r1.mean().item():.4e} | "
            f"MSE r2 {mse_r2.mean().item():.4e} | "
            f"MSE r3 {mse_r3.mean().item():.4e} \n"
            f"MSE r {mse_r.mean().item():.4e} \n"
        )

        for check_x_point in [10, 110, 510]:
            test.solver.plot_pinn_result_against_kwave_first_order(pinn=pinn, step=i, time_sampling_ratio=time_sampling_ratio, t_sampling_max=None, check_x_point=check_x_point, save_path=figure_folder_path/f'hidden_{hidden_number}_num_layers_{layers_number}/step_{i}_x_{check_x_point}.png')
        # for check_t_point in [0, 1000, 2000, 3000]:
        #     test.solver.plot_pinn_result_against_kwave_local_fixed_t(pinn=pinn, step=i, check_t_point=check_t_point+1, save_path=figure_folder_path/f'step_{i}_t_{check_t_point}.png')

        # test.save_checkpoint(pinn=pinn, optimiser=optimiser, i=i, accumulated_time=accumulated_time, path=save_model_folder_path/f'step_{i}.pt')
        # torch.save({
        #     'step': i, 
        #     'mse_s_test_history': mse_s_test_history,
        #     'mse_u_test_history': mse_u_test_history,
        #     'mse_rho_test_history': mse_rho_test_history,
        #     'mse_p_test_history': mse_p_test_history,
        #     'rel_u_test_history': rel_u_test_history,
        #     'rel_rho_test_history': rel_rho_test_history,
        #     'rel_p_test_history': rel_p_test_history,
        #     'mse_s_val_history': mse_s_val_history,
        #     'mse_u_val_history': mse_u_val_history,
        #     'mse_rho_val_history': mse_rho_val_history,
        #     'mse_p_val_history': mse_p_val_history,
        #     'rel_u_val_history': rel_u_val_history,
        #     'rel_rho_val_history': rel_rho_val_history,
        #     'rel_p_val_history': rel_p_val_history,
        #     'mse_r1_history': mse_r1_history,
        #     'mse_r2_history': mse_r2_history,
        #     'mse_r3_history': mse_r3_history,
        #     'mse_r_history': mse_r_history,
        # }, save_mse_folder_path/f'step_{i}.pt')
        # print(f"Saved checkpoint at step {i} to {save_model_folder_path/f'step_{i}.pt'}")

print("finished training process. ")