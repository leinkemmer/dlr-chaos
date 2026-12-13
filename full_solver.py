"""Full (no low-rank) semi-Lagrangian Vlasov-Poisson solver with Strang splitting."""
import numpy as np
import vp_common as v


def step_full(F, dt, scheme='spline', order=9):
    if v.problem_name == 'adv':
        return v.shift(F, v.vs * dt, v.hx, scheme, order), np.zeros(v.nx)
    F = v.shift(F, v.vs * dt / 2, v.hx, scheme, order)           # x half step
    E = v.compute_E_from_rho(v.compute_rho_from_f(F))
    F = v.shift(F.T, -E * dt, v.hv, scheme, order).T              # v step
    return v.shift(F, v.vs * dt / 2, v.hx, scheme, order), E      # x half step


def run_full(F0, dt, nsteps, scheme='spline', order=9, record=lambda n, F: None):
    F = F0.copy()
    record(0, F)
    for n in range(1, nsteps + 1):
        F, _ = step_full(F, dt, scheme, order)
        record(n, F)
    return F


def run_sat(F0, r, dt, nsteps, scheme='spline', order=9, record=lambda n, F: None):
    """Run full timesteps with a rank-r SVD truncation initially and after each step."""
    if not 1 <= r <= min(F0.shape):
        raise ValueError('r must be between 1 and the smaller dimension of F0')

    def truncate(F):
        U, singular_values, Vt = np.linalg.svd(F, full_matrices=False)
        return (U[:, :r] * singular_values[:r]) @ Vt[:r]

    F = truncate(F0)
    record(0, F)
    for n in range(1, nsteps + 1):
        F, _ = step_full(F, dt, scheme, order)
        F = truncate(F)
        record(n, F)
    return F
