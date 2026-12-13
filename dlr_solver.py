"""Dynamical low-rank semi-Lagrangian Vlasov-Poisson solver.

Strang splitting of the x- and v-advection; each advection sub-flow is integrated with the
second-order (symmetric) projector-splitting integrator K/2, S/2, L, S/2, K/2, where every
substep is solved exactly by shifts (interpolation) acting on the low-rank factors.
Alternatively, augmented BUG evolves both bases from the same initial state, solves
the Galerkin equation in their augmented spaces, and truncates back to rank r.
These BUG subflows are first-order in time despite the outer Strang splitting.
f ~ X S V^T with  hx X^T X = I,  hv V^T V = I.
"""
from functools import lru_cache

import numpy as np
import vp_common as v


def ortho(K, h, method):
    """K = Q R  ->  (X, S) with X = Q/sqrt(h), S = R sqrt(h)."""
    if method == 'qr':
        Q, R = np.linalg.qr(K, mode='reduced')
    elif method == 'svd':
        Q, sig, Wt = np.linalg.svd(K, full_matrices=False)
        R = sig[:, None] * Wt
    else:
        raise ValueError(method)
    return Q / np.sqrt(h), R * np.sqrt(h)


def lowrank_from_full(F0, r):
    """Best rank-r approximation (in the hx/hv-weighted L2 norm) of a full (nx, nv) grid
    function, returned as normalized low-rank factors (X, S, V) with f ~ X S V^T."""
    U, sig, Wt = np.linalg.svd(F0, full_matrices=False)
    X = U[:, :r] / np.sqrt(v.hx)
    V = Wt[:r, :].T / np.sqrt(v.hv)
    S = np.sqrt(v.hx * v.hv) * np.diag(sig[:r])
    return X, S, V


def initial_lowrank(r, eps=0.001, k=None):
    x0, v0 = v.initial_factors(eps, k)
    X = np.identity(v.nx)[:, :r].copy()
    V = np.zeros((v.nv, r))
    X[:, 0] = x0
    V[:, 0] = v0
    S0 = np.zeros((r, r))
    S0[0, 0] = 1.0
    Qx, Rx = np.linalg.qr(X)
    Qv, Rv = np.linalg.qr(V)
    X = Qx / np.sqrt(v.hx)
    V = Qv / np.sqrt(v.hv)
    S = (np.sqrt(v.hx) * Rx) @ S0 @ (np.sqrt(v.hv) * Rv).T
    return X, S, V


def reconstruct(X, S, V):
    return X @ S @ V.T


def rho_lowrank(X, S, V):
    return 1.0 - (X @ S) @ (v.hv * V.sum(axis=0))


@lru_cache(maxsize=None)
def _lagrange_derivative_weights(order):
    npts = order + 1
    offsets = np.arange(-(npts // 2 - 1), npts // 2 + 1)
    weights = {}
    for u, shift_by in ((0, 0), (1, -1)):
        for j in offsets:
            weight = 0.0
            for i in offsets:
                if i == j:
                    continue
                term = 1.0 / (j - i)
                for k in offsets:
                    if k != j and k != i:
                        term *= (u - k) / (j - k)
                weight += term
            offset = int(j + shift_by)
            weights[offset] = weights.get(offset, 0.0) + weight / 2
    return tuple(weights.items())


class _Ctx:
    def __init__(self, scheme, order, method):
        self.scheme, self.order, self.method = scheme, order, method

    def sh(self, U, a, h):
        return v.shift(U, a, h, self.scheme, self.order)

    def proj_shifts(self, B, a, h):
        """Matrices M[j] = h B^T T_{a[j]} B for a basis B (n, r) and shifts a (m,)."""
        n, r = B.shape
        Bs = self.sh(np.tile(B, (1, len(a))), np.repeat(a, r), h).reshape(n, len(a), r)
        return h * np.einsum('ia,ijb->jab', B, Bs)

    def derivative(self, U, h):
        """Centered derivative of the periodic interpolant at the grid points."""
        if self.scheme == 'spline':
            C = v._spline_coeffs(U)
            return (np.roll(C, -1, axis=0) - np.roll(C, 1, axis=0)) / (2 * h)
        if self.scheme != 'lagrange':
            raise ValueError(self.scheme)
        result = np.zeros_like(U)
        # Average the left and right derivatives at interpolation knots.
        for offset, weight in _lagrange_derivative_weights(self.order):
            result += weight * np.roll(U, -offset, axis=0) / h
        return result


def _bug_update(c, X, S, V, K, L, tau, direction, coefficient):
    """Augment both bases, evolve the projected advection equation, and truncate."""
    r = S.shape[0]
    Xhat, _ = ortho(np.column_stack((X, K)), v.hx, c.method)
    Vhat, _ = ortho(np.column_stack((V, L)), v.hv, c.method)
    Shat = (v.hx * Xhat.T @ X) @ S @ (v.hv * Vhat.T @ V).T

    if direction == 'x':
        D = v.hx * Xhat.T @ c.derivative(Xhat, v.hx)
        A = v.hv * Vhat.T @ (coefficient[:, None] * Vhat)
        # D is skew-symmetric; i*D and A are Hermitian.
        d, P = np.linalg.eigh(1j * (D - D.T) / 2)
        a, Q = np.linalg.eigh(A)
        Shat = P @ ((P.conj().T @ Shat @ Q) *
                    np.exp(1j * tau * d[:, None] * a[None, :])) @ Q.T
    else:
        A = v.hx * Xhat.T @ (coefficient[:, None] * Xhat)
        D = v.hv * Vhat.T @ c.derivative(Vhat, v.hv)
        a, P = np.linalg.eigh(A)
        d, Q = np.linalg.eigh(1j * (D - D.T) / 2)
        Shat = P @ ((P.T @ Shat @ Q.conj()) *
                    np.exp(-1j * tau * a[:, None] * d[None, :])) @ Q.T

    U, sig, Vt = np.linalg.svd(Shat.real, full_matrices=False)
    return Xhat @ U[:, :r], np.diag(sig[:r]), Vhat @ Vt[:r].T


def x_advection_bug(c, X, S, V, tau):
    X1, S1, _ = _x_K(c, X, S, V, tau)
    _, S2, V1 = _x_L(c, X, S, V, tau)
    return _bug_update(c, X, S, V, X1 @ S1, V1 @ S2.T, tau, 'x', v.vs)


def v_advection_bug(c, X, S, V, E, tau):
    X1, S1, _ = _v_K(c, X, S, V, E, tau)
    _, S2, V1 = _v_L(c, X, S, V, E, tau)
    return _bug_update(c, X, S, V, X1 @ S1, V1 @ S2.T, tau, 'v', E)


# ---------------------------------------------------------------------------
# x-advection:  f_t = -v f_x     (shift of x by v*tau)
# ---------------------------------------------------------------------------
def _x_K(c, X, S, V, tau):
    lam, Q = np.linalg.eigh(v.hv * V.T @ (v.vs[:, None] * V))
    K = c.sh(X @ S @ Q, lam * tau, v.hx) @ Q.T
    X, S = ortho(K, v.hx, c.method)
    return X, S, V


def _x_S(c, X, S, V, tau):
    lam, Q = np.linalg.eigh(v.hv * V.T @ (v.vs[:, None] * V))
    M = c.proj_shifts(X, -lam * tau, v.hx)
    Sh = S @ Q
    Sh = np.einsum('kab,bk->ak', M, Sh)
    return X, Sh @ Q.T, V


def _x_L(c, X, S, V, tau):
    M = c.proj_shifts(X, v.vs * tau, v.hx)
    L = np.einsum('jab,jb->ja', M, V @ S.T)
    V, St = ortho(L, v.hv, c.method)
    return X, St.T, V


def x_advection(c, X, S, V, tau):
    X, S, V = _x_K(c, X, S, V, tau / 2)
    X, S, V = _x_S(c, X, S, V, tau / 2)
    X, S, V = _x_L(c, X, S, V, tau)
    X, S, V = _x_S(c, X, S, V, tau / 2)
    return _x_K(c, X, S, V, tau / 2)


# ---------------------------------------------------------------------------
# v-advection:  f_t = E(x) f_v   (shift of v by -E*tau)
# ---------------------------------------------------------------------------
def _v_K(c, X, S, V, E, tau):
    M = c.proj_shifts(V, -E * tau, v.hv)
    K = np.einsum('iab,ib->ia', M, X @ S)
    X, S = ortho(K, v.hx, c.method)
    return X, S, V


def _v_S(c, X, S, V, E, tau):
    gam, P = np.linalg.eigh(v.hx * X.T @ (E[:, None] * X))
    M = c.proj_shifts(V, gam * tau, v.hv)
    Sh = P.T @ S
    Sh = np.einsum('kab,kb->ka', M, Sh)
    return X, P @ Sh, V


def _v_L(c, X, S, V, E, tau):
    gam, P = np.linalg.eigh(v.hx * X.T @ (E[:, None] * X))
    L = c.sh((V @ S.T) @ P, -gam * tau, v.hv) @ P.T
    V, St = ortho(L, v.hv, c.method)
    return X, St.T, V


def v_advection(c, X, S, V, E, tau):
    X, S, V = _v_K(c, X, S, V, E, tau / 2)
    X, S, V = _v_S(c, X, S, V, E, tau / 2)
    X, S, V = _v_L(c, X, S, V, E, tau)
    X, S, V = _v_S(c, X, S, V, E, tau / 2)
    return _v_K(c, X, S, V, E, tau / 2)


def step_dlr(X, S, V, dt, scheme='spline', order=9, method='qr',
             integrator='psi'):
    c = _Ctx(scheme, order, method)
    if integrator == 'psi':
        x_step, v_step = x_advection, v_advection
    elif integrator == 'bug':
        x_step, v_step = x_advection_bug, v_advection_bug
    else:
        raise ValueError('unknown DLR integrator: {}'.format(integrator))
    if v.problem_name == 'adv':
        return x_step(c, X, S, V, dt)
    X, S, V = x_step(c, X, S, V, dt / 2)
    E = v.compute_E_from_rho(rho_lowrank(X, S, V))
    X, S, V = v_step(c, X, S, V, E, dt)
    return x_step(c, X, S, V, dt / 2)


def run_dlr(r, dt, nsteps, eps=0.001, scheme='spline', order=9, method='qr',
            record=lambda n, X, S, V: None, F0=None, integrator='psi'):
    """F0, if given, overrides eps: the run starts from the best rank-r approximation of
    this full (nx, nv) grid function instead of the analytic rank-one initial value."""
    X, S, V = lowrank_from_full(F0, r) if F0 is not None else initial_lowrank(r, eps)
    record(0, X, S, V)
    for n in range(1, nsteps + 1):
        X, S, V = step_dlr(X, S, V, dt, scheme, order, method, integrator)
        record(n, X, S, V)
    return X, S, V
