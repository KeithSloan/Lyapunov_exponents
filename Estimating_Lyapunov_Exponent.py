import numpy as np
import matplotlib.pyplot as plt

# Logistic map
def logistic_map(r, x):
    return r * x * (1 - x)

# Parameters
r = 3.9              # Chaotic regime
x0 = 0.5             # Initial condition 1
x1 = x0 + 1e-8       # Initial condition 2 (tiny difference)
N = 200              # Number of iterations

# Arrays to store results
traj1 = [x0]
traj2 = [x1]
divergence = [abs(x1 - x0)]

x, y = x0, x1

for i in range(1, N):
    x = logistic_map(r, x)
    y = logistic_map(r, y)
    traj1.append(x)
    traj2.append(y)
    divergence.append(abs(y - x))

# Compute Lyapunov estimate ---------------------
# Use the linear part before saturation
log_div = np.log(divergence)

# Choose a window where the divergence is still small (typically iterations 1–30)
start, end = 1, 30   
coeffs = np.polyfit(range(start, end), log_div[start:end], 1)
lyap_estimate = coeffs[0]   # slope = Lyapunov exponent

print(f"Estimated Lyapunov exponent: {lyap_estimate:.4f}")
# Theoretical value near r=3.9 is around +0.67

# Plotting -------------------------------------
plt.figure(figsize=(12,5))

plt.subplot(1,2,1)
plt.plot(traj1, label='Trajectory 1')
plt.plot(traj2, label='Trajectory 2')
plt.title('Logistic Map Trajectories')
plt.xlabel('Iteration')
plt.ylabel('x')
plt.legend()

plt.subplot(1,2,2)
plt.semilogy(divergence)
plt.title(f'Divergence of Trajectories\nEstimated λ ≈ {lyap_estimate:.3f}')
plt.xlabel('Iteration')
plt.ylabel('Distance |Δx| (log scale)')

plt.tight_layout()
plt.show()

