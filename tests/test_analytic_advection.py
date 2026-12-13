import sys
import unittest
from pathlib import Path


def run_checks():
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

    import numpy as np

    import vp_common as v
    v.configure_problem('adv', 32, 32)

    from dlr_solver import (_Ctx, lowrank_from_full, reconstruct, v_advection,
                            v_advection_bug, x_advection, x_advection_bug)
    from full_solver import run_full, run_sat


    nx, nv = v.nx, v.nv
    dt = 0.02

    k = 0.5
    initial = np.cos(k * v.xs[:, None]) * np.exp(-0.5 * v.vs[None, :] ** 2)
    exact_x = (np.cos(k * (v.xs[:, None] - v.vs[None, :] * dt))
               * np.exp(-0.5 * v.vs[None, :] ** 2))

    for scheme in ('spline', 'lagrange'):
        np.testing.assert_allclose(run_full(initial, dt, 1, scheme, 5), exact_x, atol=2e-7)
        np.testing.assert_allclose(run_sat(initial, 2, dt, 1, scheme, 5), exact_x, atol=2e-7)
        for method in ('qr', 'svd'):
            factors = lowrank_from_full(initial, 4)
            c = _Ctx(scheme, 5, method)
            for solver in (x_advection, x_advection_bug):
                np.testing.assert_allclose(reconstruct(*solver(c, *factors, dt)),
                                           exact_x, atol=3e-6)

    initial = np.cos(k * v.xs[:, None]) * np.exp(-0.5 * v.vs[None, :] ** 2)
    E = np.cos(v.xs)
    # shift samples at v - a, and the solver passes a = -E*dt.
    exact_v = (np.cos(k * v.xs[:, None])
               * np.exp(-0.5 * (v.vs[None, :] + E[:, None] * dt) ** 2))

    for scheme in ('spline', 'lagrange'):
        actual = v.shift(initial.T, -E * dt, v.hv, scheme, 5).T
        np.testing.assert_allclose(actual, exact_v, atol=3e-4)
        for method in ('qr', 'svd'):
            factors = lowrank_from_full(initial, 4)
            c = _Ctx(scheme, 5, method)
            for solver in (v_advection, v_advection_bug):
                np.testing.assert_allclose(reconstruct(*solver(c, *factors, E, dt)),
                                           exact_v, atol=3e-4)


class AdvectionTests(unittest.TestCase):
    def test_analytic_advection(self):
        run_checks()


if __name__ == '__main__':
    run_checks()
