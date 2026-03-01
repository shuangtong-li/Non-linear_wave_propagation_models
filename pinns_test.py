import torch
import torch.nn as nn
import numpy as np
import time
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

from pinns_1d_linear_homo import MultiOutputFFN, WavePropagationModel1D
from params import LinearHomo1D

def load_checkpoint(step=20000, device=None, lambda_PDE=None):
    if lambda_PDE is not None: 
        checkpoint = torch.load(f'checkpoint/checkpoint_{step}_lambda_{lambda_PDE}.pt')
    else: 
        checkpoint = torch.load(f'checkpoint/checkpoint_{step}.pt') 

    pinn = MultiOutputFFN(in_dim=2, n_freq=64, hidden=128, layers=4).to(device)
    pinn.load_state_dict(checkpoint['model_state_dict'])
    optimiser = torch.optim.Adam(pinn.parameters(), lr=1e-3)
    optimiser.load_state_dict(checkpoint['optimizer_state_dict'])
    i = checkpoint['step']

    return pinn, optimiser, i

def plot_checkpoint(step=20000, device=None, lambda_PDE=None, save=False):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    params = LinearHomo1D()
    simulation = WavePropagationModel1D(params)

    '''load checkpoint'''
    pinn, _, _ = load_checkpoint(step=step, device=device, lambda_PDE=lambda_PDE)
    simulation.plot_model_result(pinn=pinn, step=step, lambda_PDE=lambda_PDE, save=save)

def test_supervised_learning(params: LinearHomo1D = LinearHomo1D(), N_sample_s=2048, traning_step=1000000, lambda_PDE=None):
    '''
    N_sample_pde: (int) the number of sampled points for computing MSE_PDE. 
    N_sample_src: (int) the number of sampled points for computing MSE_PDE_src.
    N_sample_s: (int) the number of sampled points for computing MSE_S (supervised learning).
    test: (bool) whether to run a quick test or the full training.
    t_trial: (float) the time step at which to plot the solution. 
    x_trial: (float) the spatial location at which to plot the solution. 
    lambda_PDE: (float) the hyperparameter for balancing two terms in the loss function.
    '''
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))

    torch.manual_seed(123)
    np.random.seed(123)

    pinn = MultiOutputFFN(in_dim=2, n_freq=64, hidden=128, layers=4).to(device)
    simulation = WavePropagationModel1D(params)
    
    optimiser = torch.optim.Adam(pinn.parameters(), lr=1e-3)

    steps = traning_step + 5
    interval = 10000
    
    '''
    start training
    '''
    if torch.cuda.is_available():
        torch.cuda.synchronize()

    plot_time = 0.0
    start_time = time.time()

    '''first part of training (only MSE_S)'''
    for i in range(int(0.5*(steps-1))):
        optimiser.zero_grad()

        # compute MSE_S
        X, Y = simulation.sample_batch(N_sample_s, device)
        pred = pinn(X)

        loss_u = nn.MSELoss()(pred[:, 0], Y[:, 0])
        loss_rho = nn.MSELoss()(pred[:, 1], Y[:, 1])
        loss_p = nn.MSELoss()(pred[:, 2], Y[:, 2])

        loss = loss_u + loss_rho + loss_p
        loss.backward()
        optimiser.step()

        '''plot the result as training progresses'''
        if i % interval == 0:
            if torch.cuda.is_available():
                torch.cuda.synchronize()

            end_time = time.time()- plot_time

            print(
                f"Step {i:5d} | "
                f"Accumulated time used {end_time - start_time:.2f} seconds \n"
                f"Total Loss {loss.item():.4e} | "
                f"Loss on u {loss_u.item():.4e} | "
                f"Loss on rho {loss_rho.item():.4e} | "
                f"Loss on p {loss_p.item():.4e} "            
                ) 
            
            plot_start_time = time.time()
            simulation.plot_model_result(step=i, pinn=pinn, save=True)
            plot_time = time.time() - plot_start_time
            
            torch.save({
                'step': i,
                'model_state_dict': pinn.state_dict(),
                'optimizer_state_dict': optimiser.state_dict(),
            }, f'checkpoint/checkpoint_{i}.pt')

def test_pinn(params: LinearHomo1D = LinearHomo1D(), N_sample_pde=500, N_sample_src=500, N_sample_s=500, lambda_PDE=1, checkpoint=150000, traning_step=1000000, save=False): 
    '''
    test pinn with different lambda_PDE
    '''
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))
    
    torch.manual_seed(123)
    np.random.seed(123)

    simulation = WavePropagationModel1D(params)

    '''load checkpoint'''
    pinn, optimiser, i = load_checkpoint(step=checkpoint, device=device)
    # simulation.plot_model_result(pinn=pinn, step=checkpoint, save=save)
    print(f"Loading checkpoint at step {i} successfully.")

    steps =  traning_step + 5
    interval = 10000

    '''change learning rate properly'''
    # for param_group in optimiser.param_groups:
    #     param_group['lr'] = 1e-4

    start_time = time.time()
    plot_time = 0.0

    '''
    start second part of training (MSE_S + MSE_PDE)
    '''
    for i in range(int(0.5*(steps-1)), steps):
        optimiser.zero_grad()

        '''compute MSE_PDE'''
        x_physics = params.x_end * torch.rand(N_sample_pde, 1, device=device)
        t_physics = params.t_end * torch.rand(N_sample_pde, 1, device=device)
        x_physics.requires_grad_(True)
        t_physics.requires_grad_(True)

        x_physics_hat, t_physics_hat, _, _, _ = simulation.scale(x=x_physics, t=t_physics)
        xt_physics_hat = torch.cat([x_physics_hat, t_physics_hat], dim=1)

        pred_physics = pinn(xt_physics_hat)
        u_physics_hat = pred_physics[:,0:1]
        rho_physics_hat = pred_physics[:,1:2]
        p_physics_hat = pred_physics[:,2:3]
    
        r1_ph, r2_ph, r3_ph = simulation.residuals_scaled(x_physics_hat, t_physics_hat, u_physics_hat, p_physics_hat, rho_physics_hat)
        MSE_PDE = (r1_ph**2 + r2_ph**2 + r3_ph**2).mean()     

        '''compute MSE_PDE at source points'''
        x_src = torch.full((N_sample_src, 1), params.x0, device=device, requires_grad=True)
        t_src = torch.rand(N_sample_src, 1, device=device, requires_grad=True)* i/steps * params.t_end
        
        x_src_hat, t_src_hat, _, _, _ = simulation.scale(x=x_src, t=t_src)
        xt_src_hat = torch.cat([x_src_hat, t_src_hat], dim=1)

        pred_src = pinn(xt_src_hat)
        u_src_hat = pred_src[:,0:1]
        rho_src_hat = pred_src[:,1:2]
        p_src_hat = pred_src[:,2:3]

        # _, _, u_src, p_src, rho_src = simulation.rescale(h_hat=u_src_hat, p_hat=p_src_hat, rho_hat=rho_src_hat)

        r1_src, r2_src, r3_src = simulation.residuals_scaled(x_src_hat, t_src_hat, u_src_hat, p_src_hat, rho_src_hat)
        MSE_PDE_src = (r1_src**2 + r2_src**2 + r3_src**2).mean()

        '''compute MSE_S'''
        X, Y = simulation.sample_batch(N_sample_s, device)
        pred = pinn(X)

        loss_u = nn.MSELoss()(pred[:, 0], Y[:, 0])
        loss_rho = nn.MSELoss()(pred[:, 1], Y[:, 1])
        loss_p = nn.MSELoss()(pred[:, 2], Y[:, 2])

        MSE_S = loss_u + loss_rho + loss_p
        
        loss = lambda_PDE * (MSE_PDE + MSE_PDE_src) + MSE_S
        loss.backward()
        optimiser.step()

        '''plot the result as training progresses'''
        if i % interval == 0:
            if torch.cuda.is_available():
                torch.cuda.synchronize()

            end_time = time.time() - plot_time

            print(
                f"Step {i:5d} | "
                f"Accumulated time used {end_time - start_time:.2f} seconds \n"
                f"Total Loss {loss.item():.4e} | \n"
                f"Loss on u {loss_u.item():.4e} | "
                f"Loss on rho {loss_rho.item():.4e} | "
                f"Loss on p {loss_p.item():.4e} | \n"
                f"Loss on PDE {MSE_PDE.item():.4e} | "
                f'r1 {r1_ph.mean().item():.4e}, r2 {r2_ph.mean().item():.4e}, r3 {r3_ph.mean().item():.4e} \n'
                f"Loss on PDE_src {MSE_PDE_src.item():.4e} \n"
                f'r1_src {r1_src.mean().item():.4e}, r2_src {r2_src.mean().item():.4e}, r3_src {r3_src.mean().item():.4e}'
            )

            plot_start_time = time.time()
            simulation.plot_model_result(step=i, pinn=pinn, save=True)
            plot_time = time.time() - plot_start_time

            torch.save({
                'step': i,
                'model_state_dict': pinn.state_dict(),
                'optimizer_state_dict': optimiser.state_dict(),
            }, f'checkpoint/checkpoint_{i}_lambda_{lambda_PDE}.pt')


def debug_pinn(params: LinearHomo1D = LinearHomo1D(), checkpoint=150000):

    """
    Debug the physical residuals over the full domain
    using uniform subsampling (memory safe).
    """

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))

    torch.manual_seed(123)
    np.random.seed(123)

    simulation = WavePropagationModel1D(params)

    # -----------------------------
    # Load trained model
    # -----------------------------
    pinn, optimiser, i = load_checkpoint(step=checkpoint, device=device)
    pinn.eval()
    print(f"Loading checkpoint at step {i} successfully.")

    optimiser.zero_grad()

    '''compute MSE_PDE'''
    x_physics = torch.full((params.Nt, 1), params.x_detector, device=device, requires_grad=True)
    t_physics = torch.linspace(0.0, params.t_end, params.Nt, device=device).unsqueeze(1)
    x_physics.requires_grad_(True)
    t_physics.requires_grad_(True)

    x_physics_hat, t_physics_hat, _, _, _ = simulation.scale(x=x_physics, t=t_physics)
    xt_physics_hat = torch.cat([x_physics_hat, t_physics_hat], dim=1)

    pred_physics = pinn(xt_physics_hat)
    u_physics_hat = pred_physics[:,0:1]
    rho_physics_hat = pred_physics[:,1:2]
    p_physics_hat = pred_physics[:,2:3]

    x_physics, t_physics, u_physics, rho_physics, p_physics = simulation.rescale(x_hat=x_physics_hat, t_hat=t_physics_hat, u_hat=u_physics_hat, p_hat=p_physics_hat, rho_hat=rho_physics_hat)
    r1_ph, r2_ph, r3_ph = simulation.residuals(x_physics, t_physics, u_physics, p_physics, rho_physics)
    # r1_ph, r2_ph, r3_ph = simulation.residuals_scaled(x_physics_hat, t_physics_hat, u_physics_hat, p_physics_hat, rho_physics_hat)
    # print(f"Mean residuals: r1 {r1_ph.mean().item():.4e}, r2 {r2_ph.mean().item():.4e}, r3 {r3_ph.mean().item():.4e}")

    t_plot = t_physics.detach().cpu().numpy().flatten()
    r1_plot = r1_ph.detach().cpu().numpy().flatten()
    r2_plot = r2_ph.detach().cpu().numpy().flatten()
    r3_plot = r3_ph.detach().cpu().numpy().flatten()

    fig, axes = plt.subplots(3, 1, figsize=(8, 8), sharex=True)

    # ---- r1 ----
    axes[0].plot(t_plot, r1_plot)
    axes[0].set_ylabel("r1")
    axes[0].set_title("Residuals vs time at x = 0.022635")

    # ---- r2 ----
    axes[1].plot(t_plot, r2_plot)
    axes[1].set_ylabel("r2")

    # ---- r3 ----
    axes[2].plot(t_plot, r3_plot)
    axes[2].set_ylabel("r3")
    axes[2].set_xlabel("t")

    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    # test_supervised_learning(traning_step=1000000)
    test_pinn(N_sample_pde=2048, N_sample_s=2048, lambda_PDE=1e-14, checkpoint=500000)
    # debug_pinn(checkpoint=500000)