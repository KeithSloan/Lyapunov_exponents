def rossler(t, state, a=0.2, b=0.2, c=5.7):
    x, y, z = state
    dx = -y - z
    dy = x + a*y
    dz = b + z*(x - c)
    return np.array([dx, dy, dz])

def rossler_jacobian(state, a=0.2, b=0.2, c=5.7):
    x, y, z = state
    return np.array([
        [0, -1, -1],
        [1,  a,  0],
        [z,  0,  x - c]
    ])
lyapunov_spectrum(rossler, rossler_jacobian)

