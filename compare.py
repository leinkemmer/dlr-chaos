"""Compare DLR and step-and-truncate (SAT) against the full solver for several variants.

Cases (one factor changed at a time w.r.t. the reference spline / pert=--eps / QR):
  ref     : cubic spline, pert = --eps (default 0.001), QR
  lagr    : Lagrange interpolation (order 9)
  pert    : initial amplitude = --eps + --pert (default 0.0011)
  svd     : SVD instead of QR orthogonalization (DLR only; full solution identical to ref)

SAT uses the best rank-r SVD approximation of the initial state, then applies
one full-solver timestep and truncates to rank r after every step. Its ref,
lagr and pert variants are compared to full in compare-sat.pdf; the DLR-only
orthogonalization variant does not apply. SAT series are saved in compare.npz.

Use --integrator bug to replace projector splitting with augmented BUG for all
DLR runs, truncating to rank r after each advection subflow. Its Galerkin
step uses the centered derivative of the selected periodic interpolant. This
BUG scheme is first-order in time, unlike symmetric projector splitting.

Five distribution_<time>.png files compare all variants at evenly spaced solver
steps, including the initial and final steps, independently of --every. Their
filenames and titles show total time, including the optional --t_start warm-up.
For ll the plots show f minus the unperturbed Maxwellian; other problems show f.
The perturbation wavenumber is 0.5 for ll and adv and 0.2 for ts.
The adv initial condition is a Gaussian in x centered at L/2 with standard
deviation L/10, multiplied by (1 + eps*cos(k*x)) and a Maxwellian in v. It
evolves only x-advection with E = phi = 0. Its electric-energy plots and saved data use a
diagnostic Poisson field calculated from the density, not the evolution field.
The electric-energy panel shows the full-reference warm-up from t=0, followed
by all variants in physical time. The other comparison panels also use total
time; times saved in compare.npz remain relative to the end of the warm-up.
"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import argparse
import os
import sys
import vp_common

p = argparse.ArgumentParser(description=__doc__,
                            formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument('--problem', choices=('ll', 'adv', 'ts'), default='ll')
p.add_argument('--T', type=float)
p.add_argument('--dt', type=float, default=0.05)
p.add_argument('--nx', type=int, default=64)
p.add_argument('--nv', type=int, default=64)
p.add_argument('--r', type=int, default=15)
p.add_argument('--integrator', choices=('psi', 'bug'),
               default='psi', help='DLR integrator (default: psi)')
p.add_argument('--order', type=int, default=9)
p.add_argument('--eps', type=float, default=0.001,
               help='base perturbation amplitude used by the ref/lagr/svd variants')
p.add_argument('--pert', type=float, default=0.0001,
               help="additional perturbation amplitude used by the 'pert' variant")
p.add_argument('--every', type=int, default=2, help='record every n steps')
p.add_argument('--deps', type=float, default=1e-6, help='perturbation shift for Lyapunov estimate')
p.add_argument('--lyap_window', type=int, default=2,
               help='maximum number of recorded steps for local Lyapunov estimates')
p.add_argument('--t_start', type=float, default=0.0,
               help='warm up with the full (no low-rank) ref solver until this time and use '
                    'the resulting state as the common initial condition for all variants, so '
                    'that the Lyapunov estimate reflects the nonlinear (saturated) regime')
p.add_argument('--out', default='compare', help='output folder for plots, data and the log of parameters used')
a = p.parse_args()
if a.T is None:
    a.T = {'ll': 15.0, 'adv': 15.0, 'ts': 40.0}[a.problem]
if a.nx < 1 or a.nv < 1 or a.r < 1 or a.every < 1 or a.lyap_window < 1:
    p.error('--nx, --nv, --r, --every, and --lyap_window must be positive')
if a.r > min(a.nx, a.nv):
    p.error('--r must not exceed --nx or --nv')
if a.t_start < 0:
    p.error('--t_start must not be negative')
if not np.isfinite(a.dt) or a.dt <= 0 or not np.isfinite(a.T):
    p.error('--dt must be positive and --T must be finite')
nsteps = int(round(a.T / a.dt))
if nsteps < 4:
    p.error('--T and --dt must provide at least four steps for five distinct distribution snapshots')
vp_common.configure_problem(a.problem, a.nx, a.nv)

os.makedirs(a.out, exist_ok=True)
with open(os.path.join(a.out, 'params.txt'), 'w') as f:
    f.write('command: {}\n'.format(' '.join(sys.argv)))
    for key, value in sorted(vars(a).items()):
        f.write('{} = {}\n'.format(key, value))

from vp_common import *
from full_solver import run_full, run_sat
from dlr_solver import run_dlr, reconstruct, rho_lowrank

snapshot_steps = np.rint(np.linspace(0, nsteps, 5)).astype(int)
snapshot_step_set = set(snapshot_steps)
full_snapshots, dlr_snapshots = {}, {}

# name -> (scheme, perturbation, method)
cases = {'pert': ('spline', a.eps + a.pert, 'qr'),
         'lagr': ('lagrange', a.eps, 'qr'),
         'svd': ('spline', a.eps, 'svd'),
         'ref': ('spline', a.eps, 'qr')}
full_key = {'ref': 'ref', 'lagr': 'lagr', 'pert': 'pert', 'svd': 'ref'}

# Warm up to the nonlinear/saturated regime with the full (no low-rank) ref solver so that the
# Lyapunov estimate is not dominated by the initial linear growth phase (--t_start option).
F_ts = None
nsteps_warm = 0
warm_t, warm_energy = [], []
if a.t_start > 0:
    nsteps_warm = int(round(a.t_start / a.dt))
    print('warm-up (full, ref) to t_start =', a.t_start, flush=True)

    def record_warm_energy(n, F):
        if n % a.every == 0 or n == nsteps_warm:
            warm_t.append(n * a.dt)
            warm_energy.append(electric_energy(compute_poisson_E_from_rho(compute_rho_from_f(F))))

    F_ts = run_full(initial_value(a.eps), a.dt, nsteps_warm, 'spline', a.order,
                    record_warm_energy)


def ic_full(eps, k=None):
    """Initial condition for perturbation amplitude eps: either the usual analytic initial
    value, or (if --t_start > 0) the common nonlinear-regime state with the extra perturbation
    (eps - a.eps) applied multiplicatively on top of it."""
    if F_ts is None:
        return initial_value(eps, k)
    if k is None:
        k = default_k
    return F_ts * (1.0 + (eps - a.eps) * np.cos(k * xs))[:, None]


ts, full, dlr, sat, ee_full, ee_dlr, ee_sat = [], {}, {}, {}, {}, {}, {}
sat_cases = ('pert', 'lagr', 'ref')


def make_rec(store, ee, lowrank, snapshots=None):
    def rec(n, *args):
        save_series = n % a.every == 0
        save_snapshot = snapshots is not None and n in snapshot_step_set
        if not save_series and not save_snapshot:
            return
        if lowrank:
            X, S, V = args
            F = reconstruct(X, S, V)
            if save_series:
                store.append(F)
                ee.append(electric_energy(compute_poisson_E_from_rho(rho_lowrank(X, S, V))))
        else:
            F = args[0].copy()
            if save_series:
                store.append(F)
                ee.append(electric_energy(compute_poisson_E_from_rho(compute_rho_from_f(F))))
        if save_snapshot:
            snapshots[n] = F
    return rec


for key in ('ref', 'lagr', 'pert'):
    scheme, eps, _ = cases[key]
    full[key], ee_full[key] = [], []
    full_snapshots[key] = {}
    print('full', key, flush=True)
    run_full(ic_full(eps), a.dt, nsteps, scheme, a.order,
             make_rec(full[key], ee_full[key], False, full_snapshots[key]))
for key, (scheme, eps, method) in cases.items():
    dlr[key], ee_dlr[key] = [], []
    dlr_snapshots[key] = {}
    print('dlr', key, flush=True)
    run_dlr(a.r, a.dt, nsteps, eps, scheme, a.order,
            method, make_rec(dlr[key], ee_dlr[key], True, dlr_snapshots[key]),
            F0=(ic_full(eps) if F_ts is not None else None), integrator=a.integrator)
for key in sat_cases:
    scheme, eps, _ = cases[key]
    sat[key], ee_sat[key] = [], []
    print('sat', key, flush=True)
    run_sat(ic_full(eps), a.r, a.dt, nsteps, scheme, a.order,
            make_rec(sat[key], ee_sat[key], False))
ts = np.arange(0, nsteps + 1, a.every) * a.dt


# Lyapunov exponent: distance between each run and the same variant started from pert + deps
deps = a.deps
fullp, dlrp, satp = {}, {}, {}
for key, (scheme, eps, method) in cases.items():
    if key != 'svd':
        fullp[key] = []
        print('full pert', key, flush=True)
        run_full(ic_full(eps + deps), a.dt, nsteps, scheme, a.order, make_rec(fullp[key], [], False))
    dlrp[key] = []
    print('dlr pert', key, flush=True)
    run_dlr(a.r, a.dt, nsteps, eps + deps, scheme, a.order, method, make_rec(dlrp[key], [], True),
            F0=(ic_full(eps + deps) if F_ts is not None else None), integrator=a.integrator)
    if key in sat_cases:
        satp[key] = []
        print('sat pert', key, flush=True)
        run_sat(ic_full(eps + deps), a.r, a.dt, nsteps, scheme, a.order,
                make_rec(satp[key], [], False))


def abs_dist(A, B):
    return np.array([np.linalg.norm(x - y) for x, y in zip(A, B)])


def lyapunov(t, d, window=a.lyap_window):
    """Return the maximum local slope of log(normalized distance)."""
    d = d / d[0]
    slopes = []
    for width in range(1, min(window, len(d) - 1) + 1):
        slopes.extend((np.log(d[width:]) - np.log(d[:-width])) /
                      (t[width:] - t[:-width]))
    return np.max(slopes) if slopes else np.nan


dist = {('DLR ' + k): abs_dist(dlr[k], dlrp[k]) for k in dlrp}
dist.update({('full ' + k): abs_dist(full[k], fullp[k]) for k in fullp})
lyap = {k: lyapunov(ts, d) for k, d in dist.items()}
sat_dist = {('SAT ' + k): abs_dist(sat[k], satp[k]) for k in sat_cases}
sat_dist.update({('full ' + k): abs_dist(full[k], fullp[k]) for k in fullp})
sat_lyap = {k: lyapunov(ts, d) for k, d in sat_dist.items()}


def rel(A, B):
    return np.array([np.linalg.norm(x - y) / np.linalg.norm(y) for x, y in zip(A, B)])


err = {k: rel(dlr[k], full[full_key[k]]) for k in cases}                      # DLR vs full
err_lagr_vs_ref = rel(dlr['lagr'], full['ref'])                               # DLR lagr vs full ref
d_dlr = {k: rel(dlr[k], dlr['ref']) for k in ('pert', 'lagr', 'svd')}          # variant diff, DLR
d_full = {k: rel(full[k], full['ref']) for k in ('pert', 'lagr')}              # variant diff, full
ee_err = {k: np.abs(np.array(ee_dlr[k]) - np.array(ee_full[full_key[k]])) for k in cases}
err_sat = {k: rel(sat[k], full[k]) for k in sat_cases}
err_sat_lagr_vs_ref = rel(sat['lagr'], full['ref'])
d_sat = {k: rel(sat[k], sat['ref']) for k in ('pert', 'lagr')}
ee_err_sat = {k: np.abs(np.array(ee_sat[k]) - np.array(ee_full[k])) for k in sat_cases}

np.savez(os.path.join(a.out, 'compare.npz'), t=ts, **{'err_' + k: v for k, v in err.items()},
         err_lagr_vs_ref=err_lagr_vs_ref,
         snapshot_t=snapshot_steps * a.dt,
         **{'ddlr_' + k: v for k, v in d_dlr.items()}, **{'dfull_' + k: v for k, v in d_full.items()},
         **{'eedlr_' + k: np.array(v) for k, v in ee_dlr.items()},
         **{'eefull_' + k: np.array(v) for k, v in ee_full.items()},
         **{'eeerr_' + k: v for k, v in ee_err.items()},
         **{'dist_' + k.replace(' ', '_'): v for k, v in dist.items()},
         lyap_names=np.array(list(lyap)), lyap_values=np.array(list(lyap.values())),
         **{'err_sat_' + k: v for k, v in err_sat.items()},
         err_sat_lagr_vs_ref=err_sat_lagr_vs_ref,
         **{'dsat_' + k: v for k, v in d_sat.items()},
         **{'eesat_' + k: np.array(v) for k, v in ee_sat.items()},
         **{'eeerr_sat_' + k: v for k, v in ee_err_sat.items()},
         **{'dist_SAT_' + k: sat_dist['SAT ' + k] for k in sat_cases},
         sat_lyap_names=np.array(['SAT ' + k for k in sat_cases]),
         sat_lyap_values=np.array([sat_lyap['SAT ' + k] for k in sat_cases]))

color_cycle = plt.rcParams['axes.prop_cycle'].by_key()['color']
colors = {
    'pert': color_cycle[0],
    'lagr': color_cycle[1],
    'svd': color_cycle[2],
    'ref': 'tab:brown',
}
plot_ts = ts + nsteps_warm * a.dt
deps_label = '{:g}'.format(deps)
if 'e' in deps_label:
    coefficient, exponent = deps_label.split('e')
    deps_label = (r'{} \times '.format(coefficient) if coefficient != '1' else '') \
        + r'10^{{{}}}'.format(int(exponent))


def plot_comparison(name, keys, energy, errors, lagr_error, differences, distances, exponents, filename):
    fig, ax = plt.subplots(2, 2, figsize=(8.5, 6.38))
    for k in keys:
        label = '{} {} - full {}'.format(name, k, full_key[k])
        ax[0, 1].semilogy(plot_ts, errors[k] + 1e-18, color=colors[k], label=label)
    if name != 'DLR':
        ax[0, 1].semilogy(plot_ts, lagr_error + 1e-18, '--', color=colors['lagr'],
                          label=name + ' lagr - full ref')
    ax[0, 1].set_title('relative error f')
    for k in differences:
        ax[1, 0].semilogy(plot_ts, differences[k] + 1e-18, color=colors[k],
                          label=name + ' ' + k + ' - ' + name + ' ref')
    for k in d_full:
        ax[1, 0].semilogy(plot_ts, d_full[k] + 1e-18, '--', color=colors[k],
                          label='full ' + k + ' - full ref')
    ax[1, 0].set_title('rel. difference between variants and reference')
    for variant in keys:
        k = name + ' ' + variant
        d = distances[k]
        ax[1, 1].semilogy(plot_ts, d / d[0], '-', color=colors[variant],
                          label='{} (lyap={:.2f})'.format(k, exponents[k]))
    for variant in ('pert', 'lagr', 'ref'):
        k = 'full ' + variant
        d = distances[k]
        ax[1, 1].semilogy(plot_ts, d / d[0], '--', color=colors[variant],
                          label='{} (lyap={:.2f})'.format(k, exponents[k]))
    ax[1, 1].set_title(r'deviation/initial deviation for $\delta = {}$'.format(deps_label))
    for k in keys:
        ax[0, 0].plot(plot_ts, energy[k], color=colors[k], label=name + ' ' + k)
    for k in ('pert', 'lagr', 'ref'):
        if k == 'ref' and warm_t:
            ax[0, 0].plot(np.r_[warm_t[:-1], plot_ts], np.r_[warm_energy[:-1], ee_full[k]],
                          '--', color=colors[k], label='full ' + k)
        else:
            ax[0, 0].plot(plot_ts, ee_full[k], '--', color=colors[k], label='full ' + k)
    ax[0, 0].set_xlim(left=0)
    if a.problem != 'adv':
        ax[0, 0].set_yscale('log')
    ax[0, 0].set_title('diagnostic electric energy' if a.problem == 'adv'
                       else 'electric energy')
    for x in (ax[0, 1], ax[1, 0], ax[1, 1]):
        x.set_xlim(left=plot_ts[0])
    for x in ax.flat:
        x.set_xlabel('t')
        x.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, filename))
    plt.close(fig)


plot_comparison('DLR', ('pert', 'lagr', 'svd'), ee_dlr, err, err_lagr_vs_ref, d_dlr, dist, lyap, 'compare.pdf')
plot_comparison('SAT', ('pert', 'lagr'), ee_sat, err_sat, err_sat_lagr_vs_ref, d_sat,
                sat_dist, sat_lyap, 'compare-sat.pdf')

snapshot_times = (snapshot_steps + nsteps_warm) * a.dt
time_tolerance = 4 * np.finfo(float).eps * max(1.0, np.max(np.abs(snapshot_times)))
for precision in range(1, 17):
    time_labels = [format(t, '.{}f'.format(precision)) for t in snapshot_times]
    if (len(set(time_labels)) == len(time_labels)
            and np.allclose([float(label) for label in time_labels], snapshot_times,
                            rtol=0, atol=time_tolerance)):
        break
else:
    time_labels = [repr(float(t)) for t in snapshot_times]
    if len(set(time_labels)) != len(time_labels):
        raise ValueError('snapshot times cannot be distinguished at floating-point precision')

equilibrium = initial_value(0.0) if a.problem == 'll' else None
snapshot_keys = ('pert', 'lagr', 'svd')
for step, time_label in zip(snapshot_steps, time_labels):
    states = [full_snapshots[full_key[k]][step] for k in snapshot_keys]
    states += [dlr_snapshots[k][step] for k in snapshot_keys]
    if equilibrium is not None:
        states = [state - equilibrium for state in states]
        vmax_plot = max(np.max(np.abs(state)) for state in states)
        vmin = -vmax_plot
        cmap = 'RdBu_r'
        colorbar_label = 'f(x, v) - f_eq(v)'
    else:
        vmin = min(state.min() for state in states)
        vmax_plot = max(state.max() for state in states)
        cmap = 'viridis'
        colorbar_label = 'f(x, v)'
    fig, axes = plt.subplots(2, len(snapshot_keys), figsize=(12, 5.6), sharex=True, sharey=True,
                             layout='constrained')
    for ax, state, title in zip(
            axes.flat, states,
            ['full ' + full_key[k] + (' (svd reference)' if k == 'svd' else '') for k in snapshot_keys]
            + ['DLR ' + k for k in snapshot_keys]):
        image = ax.imshow(state.T, origin='lower', aspect='auto',
                          extent=(xs[0] - hx / 2, xs[-1] + hx / 2,
                                  vs[0] - hv / 2, vs[-1] + hv / 2),
                          vmin=vmin, vmax=vmax_plot, cmap=cmap)
        ax.set_title(title)
        ax.set_xlabel('x')
    for ax in axes[:, 0]:
        ax.set_ylabel('v')
    fig.colorbar(image, ax=axes, label=colorbar_label)
    fig.suptitle('Distribution f(t={})'.format(time_label))
    fig.savefig(os.path.join(a.out, 'distribution_{}.png'.format(time_label)), dpi=130)
    plt.close(fig)

for k in cases:
    print('{:5s} max err DLR-full {:.3e}   final {:.3e}'.format(k, err[k].max(), err[k][-1]))
for k in sat_cases:
    print('{:5s} max err SAT-full {:.3e}   final {:.3e}'.format(k, err_sat[k].max(), err_sat[k][-1]))
for k, v in lyap.items():
    print('{:10s} max Lyapunov exponent {:.2f}'.format(k, v))
for k in sat_cases:
    print('{:10s} max Lyapunov exponent {:.2f}'.format('SAT ' + k, sat_lyap['SAT ' + k]))
for k, v in list(d_dlr.items()) + [('full ' + k, v) for k, v in d_full.items()]:
    print('{:10s} max diff to ref {:.3e}'.format(k, v.max()))
for k, v in d_sat.items():
    print('{:10s} max diff to ref {:.3e}'.format('SAT ' + k, v.max()))
