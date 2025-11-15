import nolds
import numpy as np

# Generate Lorenz-like time series (or load real data)
# Here just a dummy time series for illustration
ts = np.random.rand(1000)

# Compute largest Lyapunov exponent
lyap = nolds.lyap_r(ts, emb_dim=10, lag=1)
print(f"Largest Lyapunov exponent: {lyap:.4f}")

