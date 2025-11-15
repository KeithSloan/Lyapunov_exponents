import numpy as np

def logistic_map_lyapunov(r, x0=0.5, N=1000, discard=100):
    x = x0
    lyap_sum = 0.0
    for i in range(N):
        x = r * x * (1 - x)
        if i >= discard:  # discard transients
            lyap_sum += np.log(abs(r * (1 - 2*x)))
    return lyap_sum / (N - discard)

# Example: compute for r = 3.9
r = 3.9
lyap = logistic_map_lyapunov(r)
print(f"Lyapunov exponent for r={r}: {lyap:.4f}")

