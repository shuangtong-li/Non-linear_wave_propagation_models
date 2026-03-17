from .model import PINN, FourierPINN
from .solver import WavePropagation1D
from .trainer import PINNTrainer

__all__ = [
    "PINN",
    "FourierPINN",
    "WavePropagation1D",
    "PINNTrainer",
]