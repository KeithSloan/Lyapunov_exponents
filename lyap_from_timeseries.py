# lyap_from_timeseries.py
import numpy as np
from scipy.signal import correlate
from sklearn.neighbors import NearestNeighbors
from scipy.linalg import qr
import matplotlib.pyplot as plt

# ---------------------------
# Helpers: tau (delay) via autocorrelation
# ---------------------------
def estimate_tau_autocorr(ts, max_lag=200):
    """Find delay tau as first lag where autocorrelation falls below 1/e,
    or first zero crossing if that happens earlier."""
    ts = np.asarray(ts) - np.mean(ts)
    n = len(ts)
    acf = correlate(ts, ts, mode='full')[n-1:]  # one-sided
    acf /= acf[0]
    lags = np.arange(len(acf))
    # first lag where acf <= 1/e
    below = np.where(acf <= 1/np.e)[0]
    if below.size:
        tau = int(below[0])
    else:
        # fallback: first zero crossing
        zeros = np.where(np.diff(np.sign(acf)))[0]
        tau = int(zeros[0]) if zeros.size else 1
    return max(1, min(tau, max_lag))

# ---------------------------
# Takens embedding
# ---------------------------
def takens_embedding(ts, dim, tau):
    """Return embedded matrix of shape (N_emb, dim)."""
    ts = np.asarray(ts)
    N = len(ts)
    m = dim
    M = N - (m - 1) * tau
    if M <= 0:
        raise ValueError("Time series too short for embedding with given (dim,tau).")
    emb = np.empty((M, m))
    for i in range(m):
        emb[:, i] = ts[i * tau : i * tau + M]
    return emb

# ---------------------------
# Rosenstein algorithm (largest exponent)
# ---------------------------
def rosenstein_lyap(ts, emb_dim=None, tau=None, min_tsep=50, fit_range=(1,50), fs=1.0, plot=False):
    """
    Rosenstein et al. algorithm to estimate the largest Lyapunov exponent from a scalar time series.
    - ts: 1D numpy array
    - emb_dim: embedding dimension (if None -> 6)
    - tau: delay (if None -> estimated)
    - min_tsep: minimal temporal separation to avoid trivial neighbors (samples)
    - fit_range: tuple (start, end) indices for linear fit on mean log divergence
    - fs: sampling frequency (Hz) -> converts slope to 1/seconds if needed
    - plot: whether to show divergence curve and fit
    Returns: (lambda, fit_slope, intercept, lag_times, mean_log_div)
    """
    ts = np.asarray(ts)
    N = len(ts)
    if tau is None:
        tau = estimate_tau_autocorr(ts)
    if emb_dim is None:
        emb_dim = 6  # conservative default, user can increase
    X = takens_embedding(ts, emb_dim, tau)
    M = X.shape[0]

    # nearest neighbor search (exclude temporal neighbors within min_tsep)
    nbrs = NearestNeighbors(n_neighbors=2, algorithm='kd_tree').fit(X)
    distances, indices = nbrs.kneighbors(X)
    # indices[:,0] is self, indices[:,1] is nearest neighbor candidate
    nn_idx = indices[:,1]
    # enforce minimal temporal separation by searching next neighbor if too close
    for i in range(M):
        if abs(nn_idx[i] - i) < min_tsep:
            # find first neighbor satisfying temporal separation
            # request more neighbors
            nbrs_more = NearestNeighbors(n_neighbors=10, algorithm='kd_tree').fit(X)
            d_more, idx_more = nbrs_more.kneighbors(X[i:i+1])
            found = False
            for cand in idx_more[0]:
                if abs(int(cand) - i) >= min_tsep:
                    nn_idx[i] = int(cand)
                    found = True
                    break
            if not found:
                nn_idx[i] = -1  # mark invalid

    valid = nn_idx >= 0
    base_idx = np.where(valid)[0]
    nn_idx = nn_idx[valid]
    base_idx = base_idx

    max_evolve = M - np.maximum(base_idx, nn_idx) - 1  # how many steps we can evolve for each pair
    min_evol = np.min(max_evolve)
    if min_evol <= 2:
        raise ValueError("Not enough evolution length. Increase series length or adjust params.")

    # compute evolution: distances as function of time k
    K = min(200, int(min_evol))  # limit K to keep things stable
    divergences = np.zeros((len(base_idx), K))
    for i, (b, n) in enumerate(zip(base_idx, nn_idx)):
        for k in range(K):
            divergences[i, k] = np.linalg.norm(X[b + k] - X[n + k])
    # average over pairs
    mean_div = np.mean(divergences, axis=0)
    # avoid zeros
    mean_div[mean_div <= 0] = 1e-12
    log_mean_div = np.log(mean_div)

    # fit linear region specified by fit_range (in iterations)
    a, b = fit_range
    if b > K:
        b = K - 1
    t = np.arange(K) / fs
    # linear fit
    slope, inter = np.polyfit(t[a:b], log_mean_div[a:b], 1)

    lam = slope  # slope in per-second if fs provided
    if plot:
        plt.figure(figsize=(8,4))
        plt.plot(t, log_mean_div, 'k-', label='mean log divergence')
        plt.plot(t[a:b], slope * t[a:b] + inter, 'r--', label=f'fit slope={slope:.4f}')
        plt.xlabel('Time (s)')
        plt.ylabel('ln(<|Δ|>)')
        plt.legend()
        plt.title('Rosenstein method: largest Lyapunov exponent estimate')
        plt.show()

    return lam, slope, inter, t, log_mean_div

# ---------------------------
# Full spectrum from scalar ts via local linear tangent map estimation
# (data-driven Benettin-like)
# ---------------------------
def lyapunov_spectrum_from_ts(ts, emb_dim=6, tau=None, neighbor_k=20,
                              dt=1, reorth_interval=10, sum_time_multiplier=1.0,
                              plot_convergence=True):
    """
    Estimate full Lyapunov spectrum from scalar time series by:
      - Takens embedding -> X (M x m)
      - For each point X[i], find K nearest neighbours (in embedding space)
      - Estimate local linear map A_i that maps displacement vectors at time t to t+1:
          minimize || (X_nb_next - X_next) - A_i @ (X_nb - X[i]) || over A_i
        where X_next is X shifted by one evolution step (or by tau_step)
      - Multiply these local linear maps along the trajectory and do QR periodically to extract exponents
    Notes:
      - This is approximate and requires sufficient data, moderate embedding dim (<=8), and
        neighborhood size K large enough to fit A_i (K > m).
      - dt is samples per evolution (1 = next embedded vector). To convert exponents to 1/sec, divide by sample_period.
    Returns:
      - lyap (array length emb_dim) : estimated Lyapunov exponents (per sample step)
      - history (list of partial averages) if plot_convergence True
    """
    ts = np.asarray(ts)
    if tau is None:
        tau = estimate_tau_autocorr(ts)
    X = takens_embedding(ts, emb_dim, tau)
    M, m = X.shape
    # Build next-step matrix (shift by 1)
    X_next = X[1:]
    X = X[:-1]           # now X[i] maps to X_next[i] (so we lose last point)
    M = X.shape[0]

    # neighbours
    nbrs = NearestNeighbors(n_neighbors=neighbor_k+1, algorithm='kd_tree').fit(X)
    dists, inds = nbrs.kneighbors(X)  # includes self at inds[:,0]
    inds = inds[:, 1:]                # drop self
    # Precompute neighbors at next step indices (inds_next are inds shifted by 1)
    # but beware boundary: ensure indices +1 < M
    valid_mask = np.all(inds + 1 < M, axis=1)
    good_idx = np.where(valid_mask)[0]
    if len(good_idx) < M * 0.5:
        print("Warning: many points near the end lack future neighbours; results may be noisy.")

    # Initialize Q matrix and accumulators
    Q = np.eye(m)
    S = np.zeros(m)
    nQR = 0
    lyap_history = []
    steps = M

    # Evolve along trajectory
    for i in range(steps):
        if not valid_mask[i]:
            continue
        nbr_idx = inds[i]              # neighbor indices for point i
        Xi = X[i]                      # center
        Xi_next = X_next[i]
        # neighbor displacements at time t
        Y = (X[nbr_idx] - Xi).T       # shape (m, K)
        # their images at next time
        Yp = (X_next[nbr_idx] - Xi_next).T  # shape (m, K)

        # Solve for linear map A approximately: Yp ≈ A @ Y
        # Solve least squares for A: A = Yp @ Y.T @ inv(Y @ Y.T + eps*I)
        # to stabilize, use regularization
        YYT = Y @ Y.T
        reg = 1e-6 * np.trace(YYT) * np.eye(m)
        try:
            A = Yp @ Y.T @ np.linalg.inv(YYT + reg)
        except np.linalg.LinAlgError:
            A = Yp @ Y.T @ np.linalg.pinv(YYT + reg)

        # propagate Q: Q <- A @ Q
        Q = A @ Q

        # every reorth_interval steps, do QR and accumulate logs
        if (i % reorth_interval) == 0:
            # QR of Q (columns are evolving basis)
            try:
                Q, R = qr(Q, mode='economic')
            except Exception:
                Q = np.array(Q, copy=True)
                R = np.linalg.qr(Q)[1]
            # accumulate
            rdiag = np.abs(np.diag(R))
            # guard
            rdiag[rdiag <= 1e-12] = 1e-12
            S += np.log(rdiag)
            nQR += 1
            # re-normalize Q (already orthonormal from QR)
            # store partial Lyapunov estimates
            lyap_est = S / (nQR * reorth_interval)  # per-step log average
            lyap_history.append(lyap_est.copy())

    if nQR == 0:
        raise RuntimeError("No QR steps performed: check parameters and data length.")
    # convert from log-per-step to exponent per sample step:
    lyap = S / (nQR * reorth_interval)
    # Sort descending (largest first)
    lyap_sorted = np.sort(lyap)[::-1]

    if plot_convergence:
        # plot convergence of each exponent
        hist = np.array(lyap_history)
        iters = np.arange(len(hist)) * reorth_interval
        plt.figure(figsize=(8,5))
        for j in range(min(m, hist.shape[1])):
            plt.plot(iters, hist[:, j], label=f'λ{j+1}')
        plt.xlabel('Evolution steps (approx)')
        plt.ylabel('Lyapunov exponent (per sample step)')
        plt.legend()
        plt.title('Convergence of Lyapunov exponents (data-driven)')
        plt.show()

    return lyap_sorted, lyap_history

# ---------------------------
# Example usage
# ---------------------------
if __name__ == "__main__":
    # Example: load your experimental 1D time series here:
    # ts = np.loadtxt("my_timeseries.txt")
    # For demonstration, we'll use Lorenz x-component integration sampled in time.
    from scipy.integrate import solve_ivp

    # generate test signal (Lorenz) to exercise code:
    def lorenz_rhs(t, s, sigma=10, rho=28, beta=8/3):
        x, y, z = s
        return [sigma*(y-x), x*(rho-z)-y, x*y - beta*z]

    sol = solve_ivp(lambda t,y: lorenz_rhs(t,y), [0,100], [1.0,1.0,1.0], t_eval=np.linspace(0,100,20001))
    ts = sol.y[0]  # x-component sampled at 200 Hz

    # Rosenstein (largest)
    lam, slope, inter, tvec, logdiv = rosenstein_lyap(ts, emb_dim=6, tau=None, min_tsep=100, fit_range=(5,60), fs=200.0, plot=True)
    print("Rosenstein largest exponent (1/sec):", lam)

    # Full spectrum approx
    spectrum, hist = lyapunov_spectrum_from_ts(ts, emb_dim=6, tau=None, neighbor_k=30,
                                               dt=1, reorth_interval=10, plot_convergence=True)
    print("Approx Lyapunov spectrum (per sample step):", spectrum)
    # To convert per-sample-step to per-second, divide by sample_period (1/fs)
    print("Per-second (divide by sample period):", spectrum * 200.0)

