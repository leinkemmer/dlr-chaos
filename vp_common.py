"""Common ingredients for the semi-Lagrangian Vlasov-Poisson solvers."""
import numpy as np

nx = 64
nv = 64
L = 4 * np.pi
vmax = 6.0

xs = np.linspace(0, L, nx, endpoint=False)
hx = xs[1] - xs[0]
vs = np.linspace(-vmax, vmax, nv, endpoint=False)
hv = vs[1] - vs[0]


problem_name = 'll'
default_k = 0.5


def configure_problem(problem='ll', nx_size=64, nv_size=64):
    """Configure the selected initial value and spatial/velocity grids."""
    global nx, nv, L, xs, hx, vs, hv, initial_factors, initial_value, problem_name, default_k

    if problem not in ('ll', 'adv', 'ts'):
        raise ValueError("problem must be 'll', 'adv' or 'ts'")
    if nx_size < 1 or nv_size < 1:
        raise ValueError('grid sizes must be positive')

    problem_name = problem
    nx, nv = nx_size, nv_size
    L = 4 * np.pi if problem in ('ll', 'adv') else 10 * np.pi
    default_k = 2 * np.pi / L if problem in ('ll', 'adv') else 0.2
    xs = np.linspace(0, L, nx, endpoint=False)
    hx = xs[1] - xs[0]
    vs = np.linspace(-vmax, vmax, nv, endpoint=False)
    hv = vs[1] - vs[0]

    if problem in ('ll', 'adv'):
        def initial_factors(eps=0.001, k=None):
            if k is None:
                k = default_k
            x0 = 1.0 + eps * np.cos(k * xs)
            if problem == 'adv':
                x0 = x0 * np.exp(-0.5 * ((xs - L / 2) / (L / 10)) ** 2)
            v0 = np.exp(-0.5 * vs ** 2) / np.sqrt(2 * np.pi)
            return x0, v0

        def initial_value(eps=0.001, k=None):
            x0, v0 = initial_factors(eps, k)
            return np.outer(x0, v0)
    elif problem == 'ts':
        def initial_factors(eps=0.001, k=None):
            if k is None:
                k = default_k
            x0 = 1.0 + eps * np.cos(k * xs)
            v0 = 0.5 * (np.exp(-0.5 * (vs - 2.4) ** 2) +
                        np.exp(-0.5 * (vs + 2.4) ** 2)) / np.sqrt(2 * np.pi)
            return x0, v0

        def initial_value(eps=0.001, k=None):
            x0, v0 = initial_factors(eps, k)
            return np.outer(x0, v0)
    globals()['initial_factors'] = initial_factors
    globals()['initial_value'] = initial_value


def initial_factors(eps=0.001, k=None):
    """Rank-one factors of the linear Landau initial value."""
    if k is None:
        k = default_k
    x0 = 1.0 + eps * np.cos(k * xs)
    v0 = np.exp(-0.5 * vs ** 2) / np.sqrt(2 * np.pi)
    return x0, v0


def initial_value(eps=0.001, k=None):
    x0, v0 = initial_factors(eps, k)
    return np.outer(x0, v0)



# ---------------------------------------------------------------------------
# Periodic interpolation: (shift(U, a, h)) [i, m] = U_m(x_i - a[m])
# ---------------------------------------------------------------------------
def _spline_coeffs(U):
    n = U.shape[0]
    symbol = 2.0 / 3.0 + np.cos(2 * np.pi * np.arange(n) / n) / 3.0
    return np.real(np.fft.ifft(np.fft.fft(U, axis=0) / symbol[:, None], axis=0))


def _spline_weights(u):
    return [(1 - u) ** 3 / 6, (3 * u ** 3 - 6 * u ** 2 + 4) / 6,
            (-3 * u ** 3 + 3 * u ** 2 + 3 * u + 1) / 6, u ** 3 / 6]


def _lagrange_weights(u, npts):
    offs = np.arange(-(npts // 2 - 1), npts // 2 + 1)
    ws = []
    for m in offs:
        w = np.ones_like(u)
        for k in offs:
            if k != m:
                w = w * (u - k) / (m - k)
        ws.append(w)
    return list(offs), ws


def shift(U, a, h, scheme='spline', order=9):
    """Evaluate each column U[:, m] (periodic grid, spacing h) at x - a[m].

    scheme: 'spline' (periodic cubic spline) or 'lagrange' (polynomial of degree `order`).
    """
    n, m = U.shape
    s = np.asarray(a) / h
    fl = np.floor(s)
    u = 1.0 - (s - fl)            # evaluation point lies in [p, p+1] with p = j - fl - 1
    p = (np.arange(n)[:, None] - fl.astype(int)[None, :] - 1)
    cols = np.arange(m)[None, :]
    if scheme == 'spline':
        C = _spline_coeffs(U)
        offs, ws = [-1, 0, 1, 2], _spline_weights(u)
    elif scheme == 'lagrange':
        C = U
        offs, ws = _lagrange_weights(u, order + 1)
    else:
        raise ValueError(scheme)
    out = np.zeros_like(U, dtype=float)
    for o, w in zip(offs, ws):
        out += w[None, :] * C[(p + o) % n, cols]
    return out


# ---------------------------------------------------------------------------
# Poisson
# ---------------------------------------------------------------------------
def compute_rho_from_f(F):
    return 1.0 - hv * F.sum(axis=1)


def compute_E_from_rho(rho):
    if problem_name == 'adv':
        return np.zeros_like(rho, dtype=float)
    return compute_poisson_E_from_rho(rho)


def compute_poisson_E_from_rho(rho):
    """Compute the Poisson field, including for advection diagnostics."""
    rhohat = np.fft.fft(rho)
    k = 2 * np.pi / L * np.fft.fftfreq(len(rho), 1.0) * len(rho)
    Ehat = np.zeros_like(rhohat)
    Ehat[1:] = rhohat[1:] / (1j * k[1:])
    return np.real(np.fft.ifft(Ehat))


def electric_energy(E):
    return 0.5 * np.sum(E ** 2) * hx
