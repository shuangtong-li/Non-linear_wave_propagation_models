import json
from dataclasses import dataclass, field
from pathlib import Path
import numpy as np

with open(Path(__file__).with_name("params.json"), "r") as f:
    PARAMS = json.load(f)


@dataclass
class WaveParameters:
    config_name: str

    def __post_init__(self):

        params = PARAMS[self.config_name]

        # parameters
        p0: float = field(init=False)
        c0: float = field(init=False)
        rho0: float = field(init=False)
        alpha_0: float = field(init=False)
        source_freq: float = field(init=False)
        points_per_wavelength: int = field(init=False)
        wavelength_separation: int = field(init=False)
        pml_size: int = field(init=False)
        pml_alpha: float = field(init=False)
        CFL: float = field(init=False)

        Nt: int = field(init=False)
        BonA: float = field(init=False)
        num_cycles: int = field(init=False)
        source_pos: int = field(init=False)

        # Grid
        dx: float = field(init=False)
        Nx: int = field(init=False)

        # Medium
        sound_speed: float = field(init=False)
        f_max: float = field(init=False)

        # Source position
        x0: float = field(init=False)
        tc: float = field(init=False)
        sigma_t: float = field(init=False)

        # Sensor
        x_px: float = field(init=False)
        x: float = field(init=False)
        x_end: float = field(init=False)
        detector_pos: int = field(init=False)
        x_detector: float = field(init=False)

        # Absorption
        y: float = field(init=False)
        tau: float = field(init=False)
        eta: float = field(init=False)
        d: float = field(init=False)

        # Nonlinearity coefficient
        beta: float = field(init=False)

        # Time
        dt: float = field(init=False)
        t_end: float = field(init=False)


        # parameters
        self.p0 = params["p0"]
        self.c0 = params["c0"]
        self.rho0 = params["rho0"]
        self.alpha_0_db = params["alpha_0"]
        self.source_freq = params["source_freq"]
        self.points_per_wavelength = params["points_per_wavelength"]
        self.wavelength_separation = params["wavelength_separation"]
        self.pml_size = params["pml_size"]
        self.pml_alpha = params["pml_alpha"]
        self.CFL = params["CFL"]

        self.Nt = params["Nt"]
        self.BonA = params["BonA"]
        self.num_cycles = params["num_cycles"]
        self.source_pos = params["source_pos"]

        # Grid
        self.dx = self.c0 / (self.points_per_wavelength * self.source_freq)
        self.Nx = (self.wavelength_separation * self.points_per_wavelength + 20)

        # Medium
        self.f_max = self.c0 / (2 * self.dx)

        # Source position
        self.x0 = (self.source_pos - 1) * self.dx
        self.tc = 3.0 / self.source_freq
        self.sigma_t = 1.0 / self.source_freq

        # Sensor
        self.x_px = (self.wavelength_separation * self.points_per_wavelength)
        self.x = self.x_px * self.dx
        self.x_end = (self.x_px + 20) * self.dx

        self.detector_pos = self.source_pos + self.x_px
        self.x_detector = (self.detector_pos - 1) * self.dx

        # Absorption
        self.y = 2.0
        self.alpha_0_neper = 100 * self.alpha_0_db * (1e-6 / (2*np.pi))**self.y / (20 * np.log10(np.exp(1)))
        self.tau = -2 * self.alpha_0_neper * self.c0
        self.eta = 0.0
        self.d = 0.0

        # Nonlinearity coefficient
        self.beta = 1 + self.BonA / 2

        # Time
        self.dt = 1 / (round(self.points_per_wavelength / self.CFL) * self.source_freq)
        self.t_end = round(self.Nt * self.dt, 10)


def BonA_0() -> WaveParameters:
    return WaveParameters("BonA_0")

def BonA_2() -> WaveParameters:
    return WaveParameters("BonA_2")

def BonA_4() -> WaveParameters:
    return WaveParameters("BonA_4")

def BonA_6() -> WaveParameters:
    return WaveParameters("BonA_6")

def BonA_8() -> WaveParameters:
    return WaveParameters("BonA_8")

def BonA_10() -> WaveParameters:
    return WaveParameters("BonA_10")

def BonA_0_with_absorption() -> WaveParameters:
    return WaveParameters("BonA_0_with_absorption")

def BonA_2_no_absorption() -> WaveParameters:
    return WaveParameters("BonA_2_no_absorption")

def BonA_4_no_absorption() -> WaveParameters:
    return WaveParameters("BonA_4_no_absorption")

def BonA_6_no_absorption() -> WaveParameters:
    return WaveParameters("BonA_6_no_absorption")

def BonA_10_no_absorption() -> WaveParameters:
    return WaveParameters("BonA_10_no_absorption")