import numpy as np
import matplotlib.pyplot as plt

# Logistic map function
def logistic_map(r, x):
    return r * x * (1 - x)

# Parameters
r = 3.9                   # Chaotic regime
x0 = 0.5                   # Initial point 1
x1 = x0 + 1e-8             # Initial point 2 (very close)
N = 100                     # Number of iterations

# Arrays to store trajectory
traj1 = [x0]
traj2 = [x1]
divergence = [abs(x1 - x0)]

# Iterate the map
x, y = x0, x1
for i in range(1, N):
    x = logistic_map(r, x)
    y = logistic_map(r, y)
    traj1.append(x)
    traj2.append(y)
    divergence.append(abs(y - x))

# Plot trajectories
plt.figure(figsize=(12,5))
plt.subplot(1,2,1)
plt.plot(traj1, label='Trajectory 1')
plt.plot(traj2, label='Trajectory 2')
plt.title('Logistic Map Trajectories')
plt.xlabel('Iteration')
plt.ylabel('x')
plt.legend()

# Plot divergence (log scale)
plt.subplot(1,2,2)
plt.semilogy(divergence)
plt.title('Divergence of Nearby Trajectories')
plt.xlabel('Iteration')
plt.ylabel('Distance (log scale)')

plt.tight_layout()
plt.show()

