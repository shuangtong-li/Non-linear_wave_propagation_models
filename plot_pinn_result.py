import torch
import numpy as np
import json
from pathlib import Path

from PINN_1d import *
from utils import get_path

step = 100000

test = PINNTrainer()
config, folder_path = get_path(params=test.params)

model_type = config["model_type"]
figure_folder_path = folder_path["figure"]
check_folder_path = folder_path["check"]
time_sampling_ratio = config["time_sampling_ratio"]

pinn, optimiser, i = test.load_pinn(load_path=check_folder_path/f"step_{step}.pt", model=model_type)

for check_x_point in [10, 110, 210, 510, 810, 1010, 1210, 1510]:
    save_path = figure_folder_path/f"step_{i}_x_{check_x_point}.png"
    test.solver.plot_pinn_result_against_kwave_local(pinn=pinn, step=i, time_sampling_ratio=time_sampling_ratio, check_x_point=check_x_point, save_path=None)

