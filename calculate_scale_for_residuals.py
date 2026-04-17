from PINN_1d import *
from PINN_1d.utils import plot_3d_residuals
import matplotlib.pyplot as plt
import numpy as np

end_point = 500000

test = PINNTrainer()
# pinn, optimiser, step = test.load_pinn(load_path=f"checkpoint/FFE/step_{end_point}.pt")
pinn, optimiser, step = test.load_pinn(end_point=end_point)

r1, r2, r3 = test.calculate_residuals(pinn=pinn)

# X, T = np.meshgrid(x_range, t_range, indexing='ij')

# fig = plt.figure()
# ax = fig.add_subplot(111, projection='3d')
# ax.plot_surface(X, T, r1.detach().cpu().numpy(), cmap='viridis')
# plt.show()

