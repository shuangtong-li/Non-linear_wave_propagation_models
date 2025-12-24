import numpy as np
from pde import MemoryStorage, PDEBase, FieldCollection, ScalarField, CartesianGrid
from params import WaveParams1D

params = WaveParams1D(BonA=1.0)

def source_force(x, t, params):
    x_s = 0.1
    sigma = 0.01
    omega = 2 * np.pi * params.source_freq

    spatial = np.exp(-(x - x_s)**2 / (2 * sigma**2))
    temporal = np.sin(omega * t)

    return (params.p0 / params.rho0) * spatial * temporal

def source_mass(x, t):
    return 0.0

class NonlinearAcoustics1D(PDEBase):

    def __init__(self, params):
        self.params = params

    def evolution_rate(self, state, t=0):
        u, rho = state
        grid = u.grid
        x = grid.axes_coords[0]

        rho0 = self.params.rho0
        c0 = self.params.c0
        BonA = self.params.BonA

        p = c0**2 * (rho + (BonA / 2.0) * rho**2 / rho0)

        p_x = p.gradient(bc="auto")[0]
        u_x = u.gradient(bc="auto")[0]

        S_F = source_force(x, t, self.params)
        S_M = source_mass(x, t)

        # time derivatives
        du_dt = -(1.0 / rho0) * p_x + S_F
        drho_dt = -(2 * rho + rho0) * u_x + S_M

        return FieldCollection([du_dt, drho_dt])

Lx = 1.0
Nx = 300

grid = CartesianGrid([[0, Lx]], [Nx], periodic=False)

u0 = ScalarField(grid, 0.0)
rho0 = ScalarField(grid, 0.0)

state = FieldCollection([u0, rho0])

eq = NonlinearAcoustics1D(params)

dt = 1e-8
t_end = 2e-5

result = eq.solve(
    state,
    t_range=t_end,
    dt=dt,
    tracker=["progress", "memory"]
)

u, rho = result
p = params.c0**2 * (rho + (params.BonA / 2) * rho**2 / params.rho0)

p.plot(title="Pressure field")