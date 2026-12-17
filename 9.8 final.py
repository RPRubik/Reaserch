"""Problem 9.8 ONLY: smooth periodic Burgers, t=0.5 < shock time 1.
Run: python "9.8 final.py" [--supplementary] [--check-projection].
Five element counts: --elements 8 16 32 64 128 (odd counts also accepted).
Projection is a vectorized arithmetic average of the two endpoint copies of
every LGL5 interface, including last-to-first. Average states, evaluate the
volume RHS, average RHS. Uniform elements and equal endpoint H weights justify
arithmetic averaging.
Dissipative SAT adds a flux jump penalty a/2; dissipative projection adds chosen
volume viscosity nu=0.01*h^4. These are different dissipation operators.
Outputs: versioned PNGs in cwd; no CSV/NPZ; reference h^4 and h^5 are slope guides.
"""
import argparse
import os
from pathlib import Path
from time import process_time, perf_counter

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

METHODS = ["SAT", "Dissipative SAT", "Projection", "Dissipative projection"]
COLORS = ["navy", "firebrick", "darkorange", "forestgreen"]
STYLES = ["-", "--", "-.", ":"]
MARKERS = ["o", "s", "^", "D"]
VISCOSITY_COEFFICIENT = 0.01

DOMAIN_LENGTH = 2 * np.pi
FINAL_TIME = 0.5  # Smooth nonlinear test; sin(x) first forms a shock at t=1.
DEFAULT_GRIDS = [8, 16, 32, 64, 128]


def exact_solution(x, t):
    if not 0 <= t < 1:
        raise ValueError("The smooth Burgers reference requires 0 <= t < 1.")
    u = np.sin(x)
    for _ in range(60):
        correction = (u - np.sin(x - t * u)) / (1 + t * np.cos(x - t * u))
        u -= correction
        if np.max(np.abs(correction)) < 1e-14:
            return u
    raise RuntimeError("Exact Burgers solve did not converge.")


def project_interfaces(u):
    """Vectorized arithmetic average of each periodic LGL5 interface pair.

    Valid here because uniform LGL5 elements have equal endpoint H weights.
    The array has shape (number of elements, 5). Interior nodes are unchanged.
    """
    v = np.array(u, dtype=float, copy=True)
    avg = 0.5 * (v[:-1, -1] + v[1:, 0])
    v[:-1, -1] = avg
    v[1:, 0] = avg
    p_avg = 0.5 * (v[-1, -1] + v[0, 0])
    v[-1, -1] = p_avg
    v[0, 0] = p_avg
    return v


def interface_jump(u):
    return float(np.max(np.abs(u[:, -1] - np.roll(u[:, 0], -1))))


class Grid:
    """Uniform five-node LGL elements; no global projection matrix."""
    def __init__(self, elements):
        if elements < 2:
            raise ValueError("Use at least two elements.")
        self.elements = elements
        self.h = DOMAIN_LENGTH / elements
        xi = np.array([-1., -np.sqrt(3 / 7), 0., np.sqrt(3 / 7), 1.])
        weights = np.array([1 / 10, 49 / 90, 32 / 45, 49 / 90, 1 / 10])
        bary = np.array([1 / np.prod(xi[i] - np.delete(xi, i)) for i in range(5)])
        D = np.zeros((5, 5))
        for i in range(5):
            for j in range(5):
                if i != j:
                    D[i, j] = bary[j] / (bary[i] * (xi[i] - xi[j]))
            D[i, i] = -D[i].sum()
        self.D = 2 * D / self.h
        self.H = np.broadcast_to(self.h * weights / 2, (elements, 5)).copy()
        self.x = (np.arange(elements)[:, None] + (xi + 1) / 2) * self.h
        self.target_dt = 0.01 * self.h

    def derivative(self, u):
        return u @ self.D.T

    def exact_solution(self, t):
        return exact_solution(self.x, t)

    def volume_rhs(self, u):
        return -(self.derivative(u * u) + u * self.derivative(u)) / 3

    def sat_rhs(self, u, dissipative=False):
        r = self.volume_rhs(u)
        left = u[:, -1]
        right = np.roll(u[:, 0], -1)
        flux = (left * left + left * right + right * right) / 6
        if dissipative:
            speed = np.maximum(np.abs(left), np.abs(right))
            flux -= 0.5 * speed * (right - left)
        r[:, -1] -= (flux - 0.5 * left * left) / self.H[:, -1]
        r[:, 0] += (np.roll(flux, 1) - 0.5 * u[:, 0] ** 2) / self.H[:, 0]
        return r

    def projection_rhs(self, u, dissipative=False):
        v = project_interfaces(u)
        r = self.volume_rhs(v)
        if dissipative:
            # Chosen volume viscosity: -nu H^-1 D^T H D v.
            nu = VISCOSITY_COEFFICIENT * self.h ** 4
            gradient = self.derivative(v)
            r -= nu * ((self.H * gradient) @ self.D) / self.H
        return project_interfaces(r)

    def rhs(self, u, method):
        if method == "SAT":
            return self.sat_rhs(u)
        if method == "Dissipative SAT":
            return self.sat_rhs(u, dissipative=True)
        if method == "Projection":
            return self.projection_rhs(u)
        if method == "Dissipative projection":
            return self.projection_rhs(u, dissipative=True)
        raise ValueError(method)

    def diagnostics(self, u, r):
        energy = float(np.sum(self.H * u * u))
        rate = float(2 * np.sum(self.H * u * r))
        return energy, energy, rate

    def error(self, u, exact):
        return float(np.sqrt(np.sum(self.H * (u - exact) ** 2)))

    def mass(self, u):
        return float(np.sum(self.H * u))

    def dofs(self, projected):
        return (4 if projected else 5) * self.elements


def rk4_max_dt_over_h(method, safety=0.90, sample_elements=8):
    """Find largest RK4-stable dt/h from the operator linearized at max speed |u|=1."""
    grid = Grid(sample_elements)
    n = grid.elements * 5
    base = np.ones((grid.elements, 5))
    eps = 1e-7
    f0 = grid.rhs(base, method).ravel()
    J = np.empty((n, n))
    for j in range(n):
        pert = base.ravel().copy()
        pert[j] += eps
        J[:, j] = (grid.rhs(pert.reshape(grid.elements, 5), method).ravel() - f0) / eps
    eigs = np.linalg.eigvals(J)

    lo, hi = 1e-4, 1.0
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        z = (mid * grid.h) * eigs
        amp = np.max(np.abs(1.0 + z + 0.5 * z ** 2 + (z ** 3) / 6.0 + (z ** 4) / 24.0))
        if amp <= 1.0 + 1e-12:
            lo = mid
        else:
            hi = mid
    return safety * lo


def solve(grid_size, method, history=False, dt_scale=1.0, benchmark=False,
          check_interfaces=False, dt_over_h=None):
    """RK4 for this file's equation only. Histories are not included in timings."""
    grid = Grid(grid_size)
    projected = "projection" in method.lower()
    initial = grid.exact_solution(0)
    if projected:
        initial = project_interfaces(initial)
    base_dt = grid.target_dt if dt_over_h is None else dt_over_h * grid.h
    steps = int(np.ceil(FINAL_TIME / (base_dt * dt_scale)))
    dt = FINAL_TIME / steps
    records = []
    max_jump = 0.0

    def evaluate(u):
        nonlocal max_jump
        if projected and check_interfaces:
            max_jump = max(max_jump, interface_jump(u))
            if interface_jump(u) > 1e-12 * max(1.0, float(np.max(abs(u)))):
                raise AssertionError("An RK stage violates interface continuity.")
        return grid.rhs(u, method)

    def record(t, u):
        energy, _, rate = grid.diagnostics(u, grid.rhs(u, method))
        records.append((t, energy, energy, rate, grid.mass(u)))

    def integrate(record_history=False):
        u = initial.copy()
        if record_history:
            record(0, u)
        for step in range(steps):
            a = evaluate(u)
            b = evaluate(u + 0.5 * dt * a)
            c = evaluate(u + 0.5 * dt * b)
            d = evaluate(u + dt * c)
            u += dt * (a + 2 * b + 2 * c + d) / 6
            if record_history:
                record((step + 1) * dt, u)
        return u

    start = process_time()
    u = integrate()
    cpu = process_time() - start
    spread = 0.0
    if benchmark:
        integrate()
        samples = []
        for _ in range(3):
            count = 0
            wall_start, cpu_start = perf_counter(), process_time()
            while perf_counter() - wall_start < 1.0:
                u = integrate()
                count += 1
            samples.append((process_time() - cpu_start) / count)
        cpu = float(np.median(samples))
        spread = float((max(samples) - min(samples)) / 2)
    if history:
        u = integrate(record_history=True)
    exact = grid.exact_solution(FINAL_TIME)
    return dict(x=grid.x, u=u, exact=exact, error=grid.error(u, exact), h=grid.h,
                dof=grid.dofs(projected), cpu=cpu, spread=spread, steps=steps,
                history=np.array(records), max_interface_jump=max(max_jump, interface_jump(u)))


def check_projection():
    """Odd/even checks, including the periodic first/last copies. No images."""
    rng = np.random.default_rng(2026)
    for size in [15, 16, 17]:
        grid = Grid(size)
        u = grid.exact_solution(0)
        u = u + 0.01 * rng.standard_normal(u.shape)
        p = project_interfaces(u)
        assert interface_jump(p) == 0.0
        assert np.array_equal(project_interfaces(p), p)
        assert np.array_equal(p[:, 1:-1], u[:, 1:-1])
        np.testing.assert_allclose(grid.mass(p), grid.mass(u), atol=1e-13, rtol=1e-13)
        q = rng.standard_normal(u.shape)
        np.testing.assert_allclose(np.sum(grid.H * p * q), np.sum(grid.H * u * project_interfaces(q)),
                                   atol=1e-12, rtol=1e-12)
        np.testing.assert_allclose(p[0, 0], 0.5 * (u[-1, -1] + u[0, 0]), atol=0, rtol=0)
        np.testing.assert_allclose(project_interfaces(np.roll(u, 1, axis=0)),
                                   np.roll(p, 1, axis=0), atol=0, rtol=0)
        for method in METHODS[2:]:
            r = grid.rhs(p, method)
            np.testing.assert_allclose(grid.rhs(np.roll(p, 1, axis=0), method),
                                       np.roll(r, 1, axis=0), atol=1e-12, rtol=1e-12)
            assert interface_jump(r) == 0.0
            assert abs(grid.mass(r)) < 1e-10
            _, _, rate = grid.diagnostics(p, r)
            if method == "Projection":
                assert abs(rate) < 1e-10
            else:
                assert rate <= 1e-10
            run = solve(size, method, check_interfaces=True)
            assert run['max_interface_jump'] < 1e-12
            assert abs(run['u'][0, 0] - run['exact'][0, 0]) < 1e-12
            print(f"K={size:2d}, {method}: error={run['error']:.3e}, "
                  f"first={run['u'][0,0]:+.3e}, periodic copy={run['u'][-1,-1]:+.3e}, "
                  f"first-node exact error={run['u'][0,0]-run['exact'][0,0]:+.3e}, "
                  f"max stage jump={run['max_interface_jump']:.1e}")
    print("PASS: odd/even projection, periodic pair, unchanged interior nodes, mass, and rate checks.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--supplementary', action='store_true', help='Also save verification panels.')
    parser.add_argument('--check-projection', action='store_true', help='Run odd/even projection checks; save no images.')
    parser.add_argument('--elements', type=int, nargs=5, default=DEFAULT_GRIDS,
                        dest='grids', metavar='N', help='Exactly five refinement sizes (odd or even).')
    args = parser.parse_args()
    if args.check_projection:
        check_projection()
        return
    if any(n < 2 for n in args.grids) or any(a >= b for a, b in zip(args.grids, args.grids[1:])):
        parser.error('Use five increasing grid sizes, each at least 2.')
    print(f'SAT: interface flux jump penalty, a/2 with a=max(|u_L|,|u_R|). Projection: volume viscosity nu={VISCOSITY_COEFFICIENT}*h^4.')
    print('Timing uses 90% of each method\'s largest RK4-stable timestep.')
    print('Roundoff-scale conservation spikes are not a basis for ranking methods.')
    study = []
    for method in METHODS:
        dt_ratio = rk4_max_dt_over_h(method, safety=0.90)
        print(f"{method:22s} | max stable dt/h (90%): {dt_ratio:.4f}", flush=True)
        runs = [solve(n, method, benchmark=True, dt_over_h=dt_ratio) for n in args.grids]
        coarse = solve(args.grids[0], method, history=True)
        widths = np.array([r['h'] for r in runs])
        errors = np.array([r['error'] for r in runs])
        orders = np.log(errors[:-1] / errors[1:]) / np.log(widths[:-1] / widths[1:])
        half = solve(args.grids[-1], method, dt_scale=0.5, dt_over_h=dt_ratio)
        print(method, 'observed orders:', orders, 'finest errors dt, dt/2:', errors[-1], half['error'], flush=True)
        hist = coarse['history']
        print('  max mass drift:', np.max(abs(hist[:, 4] - hist[0, 4])), 'rate range:', hist[:, 3].min(), hist[:, 3].max(), flush=True)
        if method.startswith('Dissipative') and hist[:, 3].max() > 1e-9:
            raise RuntimeError('Positive dissipative energy/entropy rate.')
        study.append((runs, coarse))

    out = Path.cwd()
    versions = [int(p.stem.rsplit(' v', 1)[1]) for p in out.glob('9.8 final v*.png')
                if p.stem.rsplit(' v', 1)[-1].isdigit()]
    version = max(versions, default=0) + 1
    main_panels = ['error_h', 'error_cpu', 'energy_change', 'solution', 'rate', 'pointwise']
    supplementary = ['mass', 'error_dof', 'cost_dof', 'balance', 'energy', 'absolute']
    panels_to_save = [('main', main_panels)]
    if args.supplementary:
        panels_to_save.append(('supplementary', supplementary))
    labels = {
        'error_h': ('H-norm error vs mesh spacing', '$h$', '$\\|u_h-u_{exact}\\|_H$'),
        'error_cpu': ('Accuracy vs CPU time (90% max stable $\\Delta t$)', 'Integration CPU time (s)', '$\\|u_h-u_{exact}\\|_H$'),
        'energy_change': ('Signed quadratic-energy change', '$t$', '$E_h(t)-E_h(0)$'),
        'solution': ('Final solution: coarse mesh', '$x$', '$u$'),
        'rate': ('Quadratic-energy rate', '$t$', '$2u^T H r(u)$'),
        'pointwise': ('Pointwise solution error', '$x$', '$u_h-u_{exact}$'),
        'mass': ('Mass conservation error', '$t$', '$M_h(t)-M_h(0)$'),
        'error_dof': ('Accuracy vs degrees of freedom', 'Independent DOFs', '$\\|u_h-u_{exact}\\|_H$'),
        'cost_dof': ('CPU cost vs degrees of freedom', 'Independent DOFs', 'Integration CPU time (s)'),
        'balance': ('Balance defect: change minus integrated rate', '$t$', 'Balance defect'),
        'energy': ('Total quadratic energy', '$t$', '$E_h(t)$'),
        'absolute': ('Absolute quadratic-energy change', '$t$', '$|E_h(t)-E_h(0)|$'),
    }
    for name, panels in panels_to_save:
        fig, axs = plt.subplots((len(panels) + 1) // 2, 2, figsize=(15, 4.3 * ((len(panels) + 1) // 2)), layout='constrained')
        for number, (ax, key) in enumerate(zip(axs.ravel(), panels), 1):
            for i, (runs, coarse) in enumerate(study):
                hist = coarse['history']
                widths = np.array([r['h'] for r in runs])
                errors = np.array([r['error'] for r in runs])
                cpu = np.array([r['cpu'] for r in runs])
                dofs = np.array([r['dof'] for r in runs])
                spread = np.array([r['spread'] for r in runs])
                kw = dict(label=METHODS[i], color=COLORS[i], ls=STYLES[i], lw=1.7)
                if key == 'error_h':
                    ax.loglog(widths, errors, marker=MARKERS[i], **kw)
                elif key == 'error_cpu':
                    ax.loglog(cpu, errors, marker=MARKERS[i], **kw)
                    ax.errorbar(cpu, errors, xerr=spread, fmt='none', ecolor=COLORS[i], capsize=3)
                elif key == 'energy_change':
                    ax.plot(hist[:, 0], hist[:, 1] - hist[0, 1], **kw)
                elif key == 'solution':
                    ax.plot(coarse['x'].ravel(), coarse['u'].ravel(), **kw)
                elif key == 'rate':
                    ax.plot(hist[:, 0], hist[:, 3], **kw)
                elif key == 'pointwise':
                    ax.plot(coarse['x'].ravel(), coarse['u'].ravel() - coarse['exact'].ravel(), **kw)
                elif key == 'mass':
                    ax.plot(hist[:, 0], hist[:, 4] - hist[0, 4], **kw)
                elif key == 'error_dof':
                    ax.loglog(dofs, errors, marker=MARKERS[i], **kw)
                elif key == 'cost_dof':
                    ax.loglog(dofs, cpu, marker=MARKERS[i], **kw)
                    ax.errorbar(dofs, cpu, yerr=spread, fmt='none', ecolor=COLORS[i], capsize=3)
                elif key == 'balance':
                    integral = np.r_[0, np.cumsum(np.diff(hist[:, 0]) * (hist[1:, 3] + hist[:-1, 3]) / 2)]
                    ax.plot(hist[:, 0], hist[:, 1] - hist[0, 1] - integral, **kw)
                elif key == 'energy':
                    ax.plot(hist[:, 0], hist[:, 1], **kw)
                elif key == 'absolute':
                    drift = abs(hist[:, 1] - hist[0, 1])
                    ax.semilogy(hist[:, 0], np.ma.masked_less_equal(drift, 0), **kw)
            if key == 'error_h':
                widths = np.array([r['h'] for r in study[0][0]])
                anchor = study[0][0][0]['error']
                for order, line in [(4, ':'), (5, '--')]:
                    ax.loglog(widths, anchor * (widths / widths[0]) ** order, color='gray', ls=line,
                              label=rf'Reference $h^{order}$', lw=1.3)
            if key == 'solution':
                xx = np.linspace(0., DOMAIN_LENGTH, 1000)
                ax.plot(xx, exact_solution(xx, FINAL_TIME), 'k:', lw=2, label='Exact (dense grid)')
            if key == 'rate':
                ax.axhline(0, color='black', lw=.6)
            title, xlabel, ylabel = labels[key]
            ax.set(title=f'{number}. {title}', xlabel=xlabel, ylabel=ylabel)
            ax.grid(True, which='both', ls=':', alpha=.6)
            ax.legend(fontsize=9)
        for ax in axs.ravel()[len(panels):]:
            ax.set_visible(False)
        fig.suptitle(f'Problem 9.8 | {name} | smooth nonlinear test, t=0.5 (before shock formation)\nCoarse grid: {args.grids[0]} | five refinement levels | 90% max stable dt', fontsize=14)
        suffix = '' if name == 'main' else ' supplementary'
        path = out / f'9.8 final{suffix} v{version}.png'
        fig.savefig(path, dpi=200)
        plt.close(fig)
        print('Saved', path)


if __name__ == '__main__':
    main()