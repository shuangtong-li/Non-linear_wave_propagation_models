import torch
import torch.nn as nn
import numpy as np

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class PINN(nn.Module):
    def __init__(self, layers):
        super(PINN, self).__init__()
        self.layers = nn.ModuleList()

        for i in range(len(layers)-1):
            self.layers.append(nn.Linear(layers[i], layers[i+1]))

        self.activation = nn.Tanh()

    def forward(self, x, t):
        X = torch.cat([x, t], dim=1)
        for i, layer in enumerate(self.layers[:-1]):
            X = self.activation(layer(X))
        return self.layers[-1](X)

    def predict_fields(self, x, t):
        """Return uθ, ρθ, pθ"""
        out = self.forward(x, t)
        u = out[:, 0:1]
        rho = out[:, 1:2]
        p = out[:, 2:3]
        return u, rho, p


def pde_residuals(model, x, t, rho0, c0, d, BoverA, L, S_F, S_M):
    x.requires_grad_(True)
    t.requires_grad_(True)

    u, rho, p = model.predict_fields(x, t)

    # time derivatives
    du_t = torch.autograd.grad(u, t, grad_outputs=torch.ones_like(u),
                               retain_graph=True, create_graph=True)[0]
    drho_t = torch.autograd.grad(rho, t, grad_outputs=torch.ones_like(rho),
                                 retain_graph=True, create_graph=True)[0]

    # x-derivatives
    dp_x = torch.autograd.grad(p, x, grad_outputs=torch.ones_like(p),
                               retain_graph=True, create_graph=True)[0]
    du_x = torch.autograd.grad(u, x, grad_outputs=torch.ones_like(u),
                               retain_graph=True, create_graph=True)[0]
    drho_x = torch.autograd.grad(rho, x, grad_outputs=torch.ones_like(rho),
                                 retain_graph=True, create_graph=True)[0]

    # divergence term (in 1D this is just du/dx)
    div_u = du_x
    grad_p = dp_x

    # PDE residuals
    r1 = du_t + (1.0 / rho0) * grad_p - S_F

    r2 = drho_t + (2 * rho + rho0) * div_u + u * drho_x - S_M

    r3 = p - c0**2 * (
        rho + d * drho_x + (BoverA / 2) * (rho**2) / rho0 - L * rho
    )

    return r1, r2, r3


def loss_PDE(model, x_pde, t_pde, k, rho0, c0, d, BoverA, L, S_F, S_M):
    r1, r2, r3 = pde_residuals(
        model, x_pde, t_pde, rho0, c0, d, BoverA, L, S_F, S_M
    )
    mse = torch.mean(r1**2 + r2**2 + r3**2)
    return k * mse


def loss_snapshot(model, x_s, t_s, u_star, rho_star, p_star):
    u_pred, rho_pred, p_pred = model.predict_fields(x_s, t_s)
    return torch.mean((u_pred - u_star)**2 +
                      (rho_pred - rho_star)**2 +
                      (p_pred - p_star)**2)


def train_PINN(
    model,
    optimizer,
    x_snap, t_snap, u_star, rho_star, p_star,
    rho0, c0, d, BoverA, L,
    x_src,
    T_max,
    N_sample=500,
    N_src_sample=20,
    epochs=30000,
    lambda_PDE=1.0,
    lambda_S=1.0,
    k=1.0,
    curriculum_switch=5000,      # when to enable PDE residual
    time_stages=5                # curriculum scheme 2: incremental T
):
    """
    x_snap, t_snap, u_star, rho_star, p_star come from FD solver
    shapes: [N_snap, 1]
    """
    model.train()

    # convert FD data into tensors
    x_snap = torch.tensor(x_snap, dtype=torch.float32).to(device)
    t_snap = torch.tensor(t_snap, dtype=torch.float32).to(device)
    u_star = torch.tensor(u_star, dtype=torch.float32).to(device)
    rho_star = torch.tensor(rho_star, dtype=torch.float32).to(device)
    p_star = torch.tensor(p_star, dtype=torch.float32).to(device)

    # repeatedly sample PDE points inside time window
    for epoch in range(epochs):

        # --------- Curriculum 2: grow time window ---------
        stage = min(time_stages, 1 + epoch // (epochs // time_stages))
        T_curr = T_max * (stage / time_stages)

        # sample non-source points
        x_pde = torch.rand(N_sample, 1).to(device)
        t_pde = torch.rand(N_sample, 1).to(device) * T_curr

        # sample PDE points at source
        x_src_tensor = torch.ones(N_src_sample, 1).to(device) * x_src
        t_src_tensor = torch.rand(N_src_sample, 1).to(device) * T_curr

        x_pde = torch.cat([x_pde, x_src_tensor], dim=0)
        t_pde = torch.cat([t_pde, t_src_tensor], dim=0)

        # Source forcing terms at these points
        S_F = torch.zeros_like(x_pde)
        S_M = torch.zeros_like(x_pde)

        # Snapshot samples (boundary loss)
        idx = np.random.choice(len(x_snap), N_sample, replace=True)
        xs = x_snap[idx]
        ts = t_snap[idx]
        us = u_star[idx]
        rhos = rho_star[idx]
        ps = p_star[idx]

        # -------- Compute Loss ---------
        mse_S = loss_snapshot(model, xs, ts, us, rhos, ps) * lambda_S

        if epoch < curriculum_switch:
            # train only on snapshot loss
            loss = mse_S
        else:
            mse_PDE = loss_PDE(model, x_pde, t_pde,
                               k, rho0, c0, d, BoverA, L,
                               S_F, S_M)
            loss = mse_S + lambda_PDE * mse_PDE

        # Optimization
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if epoch % 500 == 0:
            print(f"Epoch {epoch}, loss={loss.item():.5e}, MSE_S={mse_S.item():.4e}")

if __name__ == "__main__":

    # Example physical constants
    rho0  = 1.2
    c0    = 343.0
    d     = 0.0
    BoverA = 1.0
    L     = 0.0

    x_snap = np.load("x_snap.npy")
    t_snap = np.load("t_snap.npy")
    u_star = np.load("u_snap.npy")
    rho_star = np.load("rho_snap.npy")
    p_star = np.load("p_snap.npy")

    layers = [2, 64, 64, 64, 64, 3]
    model = PINN(layers).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    train_PINN(
        model, optimizer,
        x_snap, t_snap, u_star, rho_star, p_star,
        rho0, c0, d, BoverA, L,
        x_src=0.5,
        T_max=1.0,
        N_sample=500,
        epochs=20000,
        lambda_PDE=1.0,
        lambda_S=1.0,
        k=1.0,
        curriculum_switch=3000,
        time_stages=6
    )
