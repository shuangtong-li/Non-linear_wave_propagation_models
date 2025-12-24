import numpy as np
import matplotlib.pyplot as plt

# Parameter range
mu = np.linspace(-2, 2, 400)

# Equilibria
x0 = np.zeros_like(mu)   # x = 0
xp = mu                  # x = +mu
xm = -mu                 # x = -mu

# Plot
plt.figure(figsize=(8, 6))

# Stable equilibrium (solid line)
plt.plot(mu, x0, 'k-', linewidth=2, label='Stable equilibrium: x = 0')

# Unstable equilibria (dashed lines)
plt.plot(mu, xp, 'r--', linewidth=2, label='Unstable equilibria: x = ±μ')
plt.plot(mu, xm, 'r--', linewidth=2)

# Bifurcation point
plt.plot(0, 0, 'ko')  # pitchfork point
plt.text(0.05, 0.1, 'Pitchfork bifurcation\nμ = 0', fontsize=11)

# Axes and labels
plt.axhline(0, color='gray', linewidth=0.5)
plt.axvline(0, color='gray', linewidth=0.5)

plt.xlabel('μ', fontsize=12)
plt.ylabel('x', fontsize=12)
plt.title(r'Bifurcation diagram of $\dot{x} = x(x^2 - \mu^2)$', fontsize=14)

plt.legend()
plt.grid(True)
plt.show()
