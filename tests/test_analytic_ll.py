import sys
import unittest
from pathlib import Path


def run_checks():
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    import vp_common as v
    v.configure_problem('ll', 32, 64)

    from full_solver import run_full, run_sat
    from dlr_solver import rho_lowrank, run_dlr


    dt, steps, rank, eps = 0.1, 200, 12, 1e-4
    initial = ((1 + eps * np.cos(0.5 * v.xs[:, None]))
               * np.exp(-0.5 * v.vs[None, :] ** 2) / np.sqrt(2 * np.pi))
    np.testing.assert_allclose(v.initial_value(eps), initial)

    # For k=0.5 the Landau root has Im(omega)=-0.153359; electric energy decays at twice that rate.
    gamma = -0.153359
    times = np.arange(steps + 1) * dt
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
    for ax, scheme in zip(axes, ('spline', 'lagrange')):
        for solver in ('full', 'sat', 'psi-qr', 'psi-svd', 'bug-qr', 'bug-svd'):
            energy = []

            def record(n, *state):
                rho = (v.compute_rho_from_f(state[0]) if len(state) == 1
                       else rho_lowrank(*state))
                energy.append(v.electric_energy(v.compute_E_from_rho(rho)))

            if solver == 'full':
                run_full(initial, dt, steps, scheme, 9, record)
            elif solver == 'sat':
                run_sat(initial, rank, dt, steps, scheme, 9, record)
            else:
                integrator, method = solver.split('-')
                run_dlr(rank, dt, steps, eps, scheme, 9, method, record,
                        integrator=integrator)

            energy = np.array(energy)
            np.testing.assert_allclose(energy[0], v.L * eps**2 / (4 * 0.5**2),
                                       rtol=1e-6)
            peaks = np.flatnonzero((energy[1:-1] > energy[:-2])
                                   & (energy[1:-1] > energy[2:])) + 1
            peaks = peaks[peaks * dt >= 5]
            assert len(peaks) >= 5, (scheme, solver, peaks)
            expected = np.exp(2 * gamma * (peaks - peaks[0]) * dt)
            np.testing.assert_allclose(energy[peaks] / energy[peaks[0]], expected,
                                       rtol=0.02, atol=0,
                                       err_msg=f'{scheme} {solver}')
            ax.semilogy(times, energy, label=solver)
            if solver == 'full':
                anchor = peaks[0]
                envelope = energy[anchor] * np.exp(2 * gamma * (times - times[anchor]))

        ax.semilogy(times, envelope, 'k--', label=r'theory')
        ax.set(title=scheme, xlabel='time')
        ax.legend(fontsize='small')

    axes[0].set_ylabel('electric energy')
    fig.tight_layout()
    fig.savefig('ee.pdf')
    plt.close(fig)


class LandauDampingTests(unittest.TestCase):
    def test_analytic_damping(self):
        run_checks()


if __name__ == '__main__':
    run_checks()
