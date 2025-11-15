import numpy as np
from numpy.linalg import qr
from scipy.integrate import ode

# -----------------------------------------------------------
# 1. Lorenz system ODE
# -----------------------------------------------------------
def lorenz(t, state, sigma=10, rho=28, beta=8/3):
    x, y, z = state
    dx = sigma*(y - x)
    dy = x*(rho - z) - y
    dz = x*y - beta*z
    return np.array([dx, dy, dz])

# -----------------------------------------------------------
# 2. Jacobian of Lorenz system
# -----------------------------------------------------------
def lorenz_jacobian(state, sigma=10, rho=28, beta=8/3):
    x, y, z = state
    return np.array([
        [-sigma,     sigma,      0     ],
        [rho - z,    -1,        -x     ],
        [y,          x,         -beta  ]
    ])

# -----------------------------------------------------------
# 3. Benettin algorithm for full Lyapunov spectrum
# -----------------------------------------------------------
def lyapunov_spectrum(system, jacobian, dim=3,
                      dt=0.01, total_time=50,
                      transient=5):
    
    steps = int(total_time / dt)
    transient_steps = int(transient / dt)

    # Initial state
    state = np.array([1.0, 1.0, 1.0])

    # Initial perturbation matrix (orthonormal)
    Q = np.eye(dim)

    # Accumulators for log stretch factors
    lyap_sum = np.zeros(dim)

    # Setup integrator for main trajectory
    solver = ode(lambda t, y: system(t, y)).set_integrator('dopri5')
    solver.set_initial_value(state, 0)

    # Setup integrators for perturbation vectors
    pert_solvers = []
    for i in range(dim):
        pert = state + Q[:, i] * 1e-6
        s = ode(lambda t, y: system(t, y)).set_integrator('dopri5')
        s.set_initial_value(pert, 0)
        pert_solvers.append(s)

    # Evolve system
    for step in range(steps):

        if not solver.successful():
            break

        # Advance main trajectory
        solver.integrate(solver.t + dt)
        state = solver.y

        # Evolve each perturbation vector
        P = np.zeros((dim, dim))
        for i in range(dim):
            pert_solvers[i].integrate(pert_solvers[i].t + dt)
            P[:, i] = pert_solvers[i].y - state

        # QR decomposition = Gram-Schmidt orthonormalisation
        Q, R = qr(P)

        if step > transient_steps:
            lyap_sum += np.log(np.abs(np.diag(R)))

        # Reinitialize perturbed trajectories
        for i in range(dim):
            pert_solvers[i].set_initial_value(state + Q[:, i] * 1e-6,
                                              solver.t)

    # Average exponents
    lyap_exponents = lyap_sum / (steps - transient_steps) / dt
    return np.sort(lyap_exponents)[::-1]   # Sort descending


# -----------------------------------------------------------
# 4. Compute and print the spectrum
# -----------------------------------------------------------
spectrum = lyapunov_spectrum(lorenz, lorenz_jacobian)
print("Lyapunov spectrum (Lorenz):")
for i, lam in enumerate(spectrum, 1):
    print(f"λ{i} = {lam:.5f}")

