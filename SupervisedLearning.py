import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import h5py

from params import LinearHomo1D
from PINN_1d import FourierPINN
from utils import plot_3d

class FourierFeatures(nn.Module):
    def __init__(self, in_dim, n_freq=64, scale=10.0):
        super().__init__()
        B = torch.randn(in_dim, n_freq) * scale
        self.register_buffer("B", B)

    def forward(self, x):
        proj = 2 * np.pi * x @ self.B
        return torch.cat([torch.sin(proj), torch.cos(proj)], dim=-1)

class FFN(nn.Module):
    def __init__(self, in_dim=2, n_freq=64, hidden=128, layers=4):
        super().__init__()
        self.ff = FourierFeatures(in_dim, n_freq)

        ff_dim = 2 * n_freq

        net = [nn.Linear(ff_dim, hidden), nn.Tanh()]
        for _ in range(layers - 1):
            net += [nn.Linear(hidden, hidden), nn.Tanh()]
        net += [nn.Linear(hidden, 1)]  # single scalar output

        self.net = nn.Sequential(*net)

    def forward(self, x):
        x = self.ff(x)
        return self.net(x)

def SupervisedLearning(params: LinearHomo1D = LinearHomo1D(), field: str = "p"):
    """
    field: 'p', 'u', or 'rho'
    """
    assert field in ["p", "u", "rho"], "field must be 'p', 'u', or 'rho'"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(123)
    np.random.seed(123)

    # load data
    with h5py.File(
        f"data/1d_kWave_Nt_{params.Nt}_Nx_{params.Nx}.mat", "r"
    ) as f:
        if field == "p":
            data_fd = np.array(f["sensor_data"]["p"]).T
        elif field == "u":
            data_fd = np.array(f["sensor_data"]["ux"]).T
        else:  # rho
            data_fd = np.array(f["sensor_data"]["rhox"]).T

    x_fd = np.linspace(0, params.dx * (params.Nx - 1), params.Nx)
    t_fd = np.linspace(0, params.dt * (params.Nt - 1), params.Nt)

    x_scale = x_fd.max()
    t_scale = t_fd.max()
    data_scale = np.std(data_fd)

    def sample_batch(N):
        ix = np.random.randint(0, params.Nx, N)
        it = np.random.randint(0, params.Nt, N)

        x = x_fd[ix] / x_scale
        t = t_fd[it] / t_scale
        y = data_fd[ix, it] / data_scale

        X = torch.tensor(np.stack([x, t], axis=1), dtype=torch.float32, device=device)
        Y = torch.tensor(y[:, None],  dtype=torch.float32, device=device)

        return X, Y

    model = FourierPINN(in_dim=2, n_freq=64, hidden=128, layers=4).to(device)
    optimizer = optim.Adam(model.parameters(), lr=1e-3)

    # training
    steps = 15001
    batch_size = 2048

    for step in range(steps):
        X, Y = sample_batch(batch_size)
        pred = model(X)

        loss = nn.MSELoss()(pred, Y)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if step % 5000 == 0:
            print(f"[{field}] Step {step:5d} | Loss {loss.item():.6f}")

        # plot every 5000 steps
        if step % 5000 == 0:
            model.eval()
            with torch.no_grad():
                Xg, Tg = np.meshgrid(x_fd, t_fd, indexing="ij")
                X_full = torch.tensor(np.stack([Xg.ravel() / x_scale, Tg.ravel() / t_scale], axis=1 ), dtype=torch.float32, device=device)
                pred_full = (model(X_full).cpu().numpy().reshape(params.Nx, params.Nt) * data_scale)

                plot_3d(Xg, Tg, data_fd, pred_full, step, label=field)

            model.train()

if __name__ == "__main__":
    SupervisedLearning(field="p")     # or "u" or "rho"
