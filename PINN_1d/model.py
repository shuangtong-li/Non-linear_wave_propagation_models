import torch
import torch.nn as nn
import numpy as np
import math

class FourierFeatures(nn.Module):
    def __init__(self, in_dim, n_freq=64, scale=10.0):
        super().__init__()
        B = torch.randn(in_dim, n_freq) * scale
        self.register_buffer("B", B)

    def forward(self, x):
        proj = 2 * np.pi * x @ self.B
        return torch.cat([torch.sin(proj), torch.cos(proj)], dim=-1)

class FourierPINN(nn.Module):
    def __init__(self, in_dim=2, n_freq=64, hidden=128, layers=4, scale=10.0):
        super().__init__()

        self.ff = FourierFeatures(in_dim, n_freq, scale=scale)
        ff_dim = 2 * n_freq

        # trunk for u
        trunk_u = [nn.Linear(ff_dim, hidden), nn.Softplus()]
        for _ in range(layers - 1):
            trunk_u += [nn.Linear(hidden, hidden), nn.Softplus()]
        self.trunk_u = nn.Sequential(*trunk_u)
        self.head_u = nn.Linear(hidden, 1)

        # trunk for rho
        trunk_rho = [nn.Linear(ff_dim, hidden), nn.Softplus()]
        for _ in range(layers - 1):
            trunk_rho += [nn.Linear(hidden, hidden), nn.Softplus()]
        self.trunk_rho = nn.Sequential(*trunk_rho)
        self.head_rho = nn.Linear(hidden, 1)

        # trunk for p
        trunk_p = [nn.Linear(ff_dim, hidden), nn.Softplus()]
        for _ in range(layers - 1):
            trunk_p += [nn.Linear(hidden, hidden), nn.Softplus()]
        self.trunk_p = nn.Sequential(*trunk_p)
        self.head_p = nn.Linear(hidden, 1)

    def forward(self, x):
        x = self.ff(x)

        hu = self.trunk_u(x)
        hrho = self.trunk_rho(x)
        hp = self.trunk_p(x)

        u = self.head_u(hu)
        rho = self.head_rho(hrho)
        p = self.head_p(hp)

        return torch.cat([u, rho, p], dim=1)

    def initialize_amplitude(self, amp_u=1.0, amp_rho=1.0, amp_p=1.0):
        """
        Initialize the model with given amplitude scales.
        """
        # initialize u head
        nn.init.normal_(self.head_u.weight, mean=0.0, std=amp_u)
        nn.init.constant_(self.head_u.bias, 0.0)

        # initialize rho head
        nn.init.normal_(self.head_rho.weight, mean=0.0, std=amp_rho)
        nn.init.constant_(self.head_rho.bias, 0.0)

        # initialize p head
        nn.init.normal_(self.head_p.weight, mean=0.0, std=amp_p)
        nn.init.constant_(self.head_p.bias, 0.0)

class FourierPINN_coupled(nn.Module):
    def __init__(self, in_dim=2, n_freq=64, hidden=128, layers=4, scale=10.0):
        super().__init__()

        self.ff = FourierFeatures(in_dim, n_freq, scale)
        ff_dim = 2 * n_freq

        # Shared backbone
        backbone = [
            nn.Linear(ff_dim, hidden),
            nn.Softplus()
        ]
        for _ in range(layers - 1):
            backbone += [
                nn.Linear(hidden, hidden),
                nn.Softplus()
            ]

        self.backbone = nn.Sequential(*backbone)

        self.head_u = nn.Linear(hidden, 1)
        self.head_rho = nn.Linear(hidden, 1)
        self.head_p = nn.Linear(hidden, 1)

    def forward(self, x):
        x = self.ff(x)
        h = self.backbone(x)

        u = self.head_u(h)
        rho = self.head_rho(h)
        p = self.head_p(h)

        return torch.cat([u, rho, p], dim=1)

class StandardPINN(nn.Module):
    def __init__(self, in_dim=2, hidden=64, layers=4):
        super().__init__()

        def build_trunk():
            net = [nn.Linear(in_dim, hidden), nn.Softplus()]
            for _ in range(layers - 1):
                net += [nn.Linear(hidden, hidden), nn.Softplus()]
            return nn.Sequential(*net)

        # trunk for u
        self.trunk_u = build_trunk()
        self.head_u = nn.Linear(hidden, 1)

        # trunk for rho
        self.trunk_rho = build_trunk()
        self.head_rho = nn.Linear(hidden, 1)

        # trunk for p
        self.trunk_p = build_trunk()
        self.head_p = nn.Linear(hidden, 1)

    def forward(self, x):
        
        hu = self.trunk_u(x)
        hrho = self.trunk_rho(x)
        hp = self.trunk_p(x)

        u = self.head_u(hu)
        rho = self.head_rho(hrho)
        p = self.head_p(hp)

        return torch.cat([u, rho, p], dim=1)

'''The following SIREN network is based on Sitzmann et al.'s paper and their code. '''
class SineLayer(nn.Module):
    def __init__(self, in_dim, out_dim, is_first=False, omega_0=30):
        super().__init__()
        self.omega_0 = omega_0
        self.is_first = is_first
        self.linear = nn.Linear(in_dim, out_dim)
        self.init_weights()

    def init_weights(self):
        with torch.no_grad():
            if self.is_first:
                self.linear.weight.uniform_(-1 / self.linear.in_features,
                                             1 / self.linear.in_features)
            else:
                bound = math.sqrt(6 / self.linear.in_features) / self.omega_0
                self.linear.weight.uniform_(-bound, bound)

    def forward(self, x):
        return torch.sin(self.omega_0 * self.linear(x))

class SIRENPINN(nn.Module):
    def __init__(self, in_dim=2, hidden=128, layers=4):
        super().__init__()

        first_omega_0 = 30
        hidden_omega_0 = 10

        def build_trunk():
            net = [SineLayer(in_dim, hidden, is_first=True, omega_0=first_omega_0)]
            for _ in range(layers - 1):
                net.append(SineLayer(hidden, hidden, omega_0=hidden_omega_0))
            return nn.Sequential(*net)

        self.trunk_u = build_trunk()
        self.trunk_rho = build_trunk()
        self.trunk_p = build_trunk()

        self.head_u = nn.Linear(hidden, 1)
        self.head_rho = nn.Linear(hidden, 1)
        self.head_p = nn.Linear(hidden, 1)

        self.init_heads()

    def init_heads(self):
        with torch.no_grad():
            for head in [self.head_u, self.head_rho, self.head_p]:
                bound = math.sqrt(6 / head.in_features) / 30
                head.weight.uniform_(-bound, bound)

    def forward(self, x):
        hu = self.trunk_u(x)
        hrho = self.trunk_rho(x)
        hp = self.trunk_p(x)

        u = self.head_u(hu)
        rho = self.head_rho(hrho)
        p = self.head_p(hp)

        return torch.cat([u, rho, p], dim=1)