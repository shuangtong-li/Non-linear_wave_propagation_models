from dataclasses import dataclass

@dataclass
class WaveParams1D:
    p0: float = 5e6
    c0: float = 1500.0
    rho0: float = 1000.0
    BonA: float = 1.0
    tau: float = 0.0
    eta: float = 0.0
    d: float = 0.0
    source_freq: float = 1e6
    alpha_0: float = 1.0
    y: float = 1.0
    Nx: int = 500
    Nt: int = 500
    t_end: float = 2e-5