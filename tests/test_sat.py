import sys
import unittest
from pathlib import Path


def run_checks():
    import numpy as np

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

    import vp_common as v


    v.configure_problem('ts', 12, 14)
    from full_solver import run_full, step_full, run_sat


    rng = np.random.default_rng(42)
    initial = v.initial_value(0.001) + 0.02 * rng.normal(size=(12, 14))


    def truncate(state, r):
        u, s, vt = np.linalg.svd(state, full_matrices=False)
        return (u[:, :r] * s[:r]) @ vt[:r]


    for scheme in ('spline', 'lagrange'):
        for r in (2, 12):
            recorded = []
            original = initial.copy()
            final = run_sat(initial, r, 0.05, 3, scheme, 5,
                            lambda n, state: recorded.append((n, state.copy())))
            np.testing.assert_array_equal(initial, original)
            expected = truncate(initial, r)
            for n, state in recorded:
                np.testing.assert_allclose(state, expected, atol=1e-13)
                assert np.linalg.matrix_rank(state, tol=1e-11) <= r
                if n < 3:
                    expected = truncate(step_full(expected, 0.05, scheme, 5)[0], r)
            assert [n for n, _ in recorded] == [0, 1, 2, 3]
            np.testing.assert_allclose(final, recorded[-1][1])
            if r == 12:
                np.testing.assert_allclose(final, run_full(initial, 0.05, 3, scheme, 5),
                                           atol=1e-13)
            else:
                once = truncate(run_full(initial, 0.05, 3, scheme, 5), r)
                assert np.linalg.norm(final - once) > 1e-7


class SATTests(unittest.TestCase):
    def test_truncation(self):
        run_checks()

if __name__ == '__main__':
    run_checks()
