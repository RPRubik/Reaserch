"""Problem 10.8 ONLY: periodic Euler, single-block classical p=1 SBP.
Run: python "10.8 final.py" [--supplementary] [--check-projection].
Five node counts: --nodes 17 33 65 129 257. Outputs: versioned PNGs in cwd.
Projection averages the duplicated endpoints, componentwise in conservative U;
the same average is applied to the RHS. Interior nodes are not duplicated.
Dissipative SAT uses an entropy-variable interface penalty with coefficient a/2;
dissipative projection uses chosen volume viscosity nu=0.001*h^2 on entropy w.
These distinct operators must not be interpreted as an isolated coupling comparison.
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
VISCOSITY_COEFFICIENT = 0.001

GAMMA = 1.4


def prim_to_cons(rho, u, p):
    E = p / (GAMMA - 1.0) + 0.5 * rho * (u ** 2)
    return np.column_stack([rho, rho * u, E])


def cons_to_prim(U):
    rho = U[:, 0]
    inv_rho = 1.0 / rho
    u = U[:, 1] * inv_rho
    E = U[:, 2]
    p = (GAMMA - 1.0) * (E - 0.5 * rho * (u ** 2))
    return rho, u, p


def entropy_variables(U):
    """Computes mathematical entropy density S(U) and entropy variables W(U).
    Matches Eq. (10.10) and (10.12) in Hicken, Del Rey Fernandez, and Zingg.
    """
    rho, u, p = cons_to_prim(U)
    s = np.log(p) - GAMMA * np.log(rho)
    S_val = -rho * s / (GAMMA - 1.0)

    inv_p = 1.0 / p
    w1 = (GAMMA - s) / (GAMMA - 1.0) - 0.5 * rho * (u ** 2) * inv_p
    w2 = rho * u * inv_p
    w3 = -rho * inv_p
    W = np.column_stack([w1, w2, w3])
    return S_val, W


def log_mean(a, b):
    """Ismail & Roe (2009) Appendix B logarithmic mean."""
    zeta = a / b
    f = (zeta - 1.0) / (zeta + 1.0)
    u = f * f
    small = u < 1e-4
    F = np.empty_like(u)
    u_s = u[small]
    F[small] = 1.0 + u_s / 3.0 + (u_s * u_s) / 5.0 + (u_s * u_s * u_s) / 7.0
    reg = ~small
    F[reg] = np.log(zeta[reg]) / (2.0 * f[reg])
    return (a + b) / (2.0 * F)


def ismail_roe_flux_vec(U_L, U_R):
    """Ismail & Roe entropy-conservative two-state flux."""
    rho_L, u_L, p_L = cons_to_prim(U_L)
    rho_R, u_R, p_R = cons_to_prim(U_R)

    z1_L = np.sqrt(rho_L / p_L)
    z2_L = np.sqrt(rho_L * p_L)
    z3_L = z1_L * u_L

    z1_R = np.sqrt(rho_R / p_R)
    z2_R = np.sqrt(rho_R * p_R)
    z3_R = z1_R * u_R

    z1_avg = 0.5 * (z1_L + z1_R)
    z2_avg = 0.5 * (z2_L + z2_R)
    z3_avg = 0.5 * (z3_L + z3_R)

    z1_ln = log_mean(z1_L, z1_R)
    z2_ln = log_mean(z2_L, z2_R)

    rho_hat = z1_avg * z2_ln
    u_hat = z3_avg / z1_avg
    p1_hat = z2_avg / z1_avg
    p2_hat = ((GAMMA + 1.0) / (2.0 * GAMMA)) * (z2_ln / z1_ln) + ((GAMMA - 1.0) / (2.0 * GAMMA)) * p1_hat
    h_hat = (GAMMA / (GAMMA - 1.0)) * (p2_hat / rho_hat) + 0.5 * (u_hat ** 2)

    f1 = rho_hat * u_hat
    f2 = f1 * u_hat + p1_hat
    f3 = f1 * h_hat
    return np.column_stack([f1, f2, f3])


def entropy_jacobian_dUdW(U_avg):
    """Symmetric positive-definite Jacobian dU/dW evaluated at state U_avg."""
    rho = U_avg[0]
    u = U_avg[1] / rho
    E = U_avg[2]
    p = (GAMMA - 1.0) * (E - 0.5 * rho * (u ** 2))
    a2 = GAMMA * p / rho
    H_ent = a2 / (GAMMA - 1.0) + 0.5 * (u ** 2)

    return np.array([
        [rho, rho * u, E],
        [rho * u, rho * (u ** 2) + p, rho * u * H_ent],
        [E, rho * u * H_ent, rho * (H_ent ** 2) - a2 * p / (GAMMA - 1.0)]
    ])


FINAL_TIME = 1.0
DEFAULT_GRIDS = [17, 33, 65, 129, 257]


def exact_solution(x, t):
    return prim_to_cons(1 + 0.98 * np.sin(2 * np.pi * (x - 0.1 * t)),
                        np.full_like(x, 0.1), np.full_like(x, 20.0))


def project_interfaces(U):
    """Average conservative variables at the duplicated periodic endpoints."""
    V = np.array(U, dtype=float, copy=True)
    average = 0.5 * (V[-1] + V[0])
    V[-1] = average
    V[0] = average
    return V


def interface_jump(U):
    return float(np.max(np.abs(U[-1] - U[0])))


def physical_flux(U):
    rho, velocity, pressure = cons_to_prim(U)
    return np.column_stack([rho * velocity, rho * velocity ** 2 + pressure,
                            velocity * (U[:, 2] + pressure)])


class Grid:
    """Classical p=1 SBP Euler discretization on [-1,1]."""
    def __init__(self, nodes):
        if nodes < 3:
            raise ValueError("Use at least three nodes.")
        self.nodes = nodes
        self.x = np.linspace(-1., 1., nodes)
        self.h = 2 / (nodes - 1)
        self.H = np.full((nodes, 1), self.h)
        self.H[[0, -1]] *= 0.5
        self.target_dt = 0.005 * self.h

    def derivative(self, U):
        result = np.empty_like(U)
        result[0] = (U[1] - U[0]) / self.h
        result[-1] = (U[-1] - U[-2]) / self.h
        result[1:-1] = (U[2:] - U[:-2]) / (2 * self.h)
        return result

    def derivative_transpose(self, V):
        result = np.zeros_like(V)
        result[0] -= V[0] / self.h
        result[1] += V[0] / self.h
        result[-2] -= V[-1] / self.h
        result[-1] += V[-1] / self.h
        result[:-2] -= V[1:-1] / (2 * self.h)
        result[2:] += V[1:-1] / (2 * self.h)
        return result

    def exact_solution(self, t):
        return exact_solution(self.x, t)

    def volume_rhs(self, U):
        rho, _, pressure = cons_to_prim(U)
        if not np.all(np.isfinite(U)) or np.any(rho <= 0) or np.any(pressure <= 0):
            raise RuntimeError("Euler density or pressure lost positivity.")
        flux = ismail_roe_flux_vec(U[:-1], U[1:])
        ends = physical_flux(U[[0, -1]])
        r = np.empty_like(U)
        r[1:-1] = -(flux[1:] - flux[:-1]) / self.h
        r[0] = -(flux[0] - ends[0]) / self.H[0]
        r[-1] = -(ends[1] - flux[-1]) / self.H[-1]
        return r

    def sat_rhs(self, U, dissipative=False):
        r = self.volume_rhs(U)
        flux = ismail_roe_flux_vec(U[-1:], U[:1])[0]
        ends = physical_flux(U[[0, -1]])
        r[0] += (flux - ends[0]) / self.H[0]
        r[-1] -= (flux - ends[1]) / self.H[-1]
        if dissipative:
            _, w = entropy_variables(U[[0, -1]])
            average = 0.5 * (U[0] + U[-1])
            rho, velocity, pressure = cons_to_prim(average[None, :])
            speed = float((abs(velocity) + np.sqrt(GAMMA * pressure / rho))[0])
            penalty = 0.5 * speed * entropy_jacobian_dUdW(average) @ (w[0] - w[1])
            r[0] -= penalty / self.H[0]
            r[-1] += penalty / self.H[-1]
        return r

    def projection_rhs(self, U, dissipative=False):
        V = project_interfaces(U)
        r = self.volume_rhs(V)
        if dissipative:
            _, w = entropy_variables(V)
            nu = VISCOSITY_COEFFICIENT * self.h ** 2
            r -= nu * self.derivative_transpose(self.H * self.derivative(w)) / self.H
        return project_interfaces(r)

    def rhs(self, U, method):
        if method == "SAT":
            return self.sat_rhs(U)
        if method == "Dissipative SAT":
            return self.sat_rhs(U, dissipative=True)
        if method == "Projection":
            return self.projection_rhs(U)
        if method == "Dissipative projection":
            return self.projection_rhs(U, dissipative=True)
        raise ValueError(method)

    def diagnostics(self, U, r):
        entropy, w = entropy_variables(U)
        energy = float(np.sum(self.H[:, 0] * U[:, 2]))
        return energy, float(np.sum(self.H[:, 0] * entropy)), float(np.sum(self.H * w * r))

    def error(self, U, exact):
        return float(np.sqrt(np.sum(self.H[:, 0] * (U[:, 0] - exact[:, 0]) ** 2)))

    def mass(self, U):
        return float(np.sum(self.H[:, 0] * U[:, 0]))

    def dofs(self, projected):
        return 3 * (self.nodes - 1 if projected else self.nodes)


def solve(grid_size, method, history=False, dt_scale=1.0, benchmark=False,
          check_interfaces=False):
    """RK4 for this file's equation only. Histories are not included in timings."""
    grid = Grid(grid_size)
    projected = "projection" in method.lower()
    initial = grid.exact_solution(0)
    if projected:
        initial = project_interfaces(initial)
    steps = int(np.ceil(FINAL_TIME / (grid.target_dt * dt_scale)))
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
        energy, entropy, rate = grid.diagnostics(u, grid.rhs(u, method))
        records.append((t, entropy, energy, rate, grid.mass(u)))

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
    for size in [16, 17, 18]:
        grid = Grid(size)
        u = grid.exact_solution(0)
        u = u + 0.01 * rng.standard_normal(u.shape)
        p = project_interfaces(u)
        assert interface_jump(p) == 0.0
        assert np.array_equal(project_interfaces(p), p)
        assert np.array_equal(p[1:-1], u[1:-1])
        np.testing.assert_allclose(grid.mass(p), grid.mass(u), atol=1e-13, rtol=1e-13)
        q = rng.standard_normal(u.shape)
        np.testing.assert_allclose(np.sum(grid.H * p * q), np.sum(grid.H * u * project_interfaces(q)),
                                   atol=1e-12, rtol=1e-12)
        np.testing.assert_allclose(p[0], 0.5 * (u[-1] + u[0]), atol=0, rtol=0)
        for method in METHODS[2:]:
            r = grid.rhs(p, method)
            assert interface_jump(r) == 0.0
            assert abs(grid.mass(r)) < 1e-10
            _, _, rate = grid.diagnostics(p, r)
            if method == "Projection":
                assert abs(rate) < 1e-10
            else:
                assert rate <= 1e-10
            run = solve(size, method, check_interfaces=True)
            assert run['max_interface_jump'] < 1e-12
            print(f"N={size:2d} ({size-1} cells), {method}: density error={run['error']:.3e}, "
                  f"max componentwise stage jump={run['max_interface_jump']:.1e}")
    print("PASS: odd/even projection, periodic pair, unchanged interior nodes, mass, and rate checks.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--supplementary', action='store_true', help='Also save verification panels.')
    parser.add_argument('--check-projection', action='store_true', help='Run odd/even projection checks; save no images.')
    parser.add_argument('--nodes', type=int, nargs=5, default=DEFAULT_GRIDS,
                        dest='grids', metavar='N', help='Exactly five refinement sizes (odd or even).')
    args = parser.parse_args()
    if args.check_projection:
        check_projection()
        return
    if any(n < 3 for n in args.grids) or any(a >= b for a, b in zip(args.grids, args.grids[1:])):
        parser.error('Use five increasing grid sizes, each at least 3.')
    print(f'SAT: entropy jump penalty, a/2 at the periodic interface. '
          f'Projection: volume entropy viscosity nu={VISCOSITY_COEFFICIENT}*h^2.')
    print('Timing uses the small common timestep, not each method\'s largest stable timestep.')
    print('Roundoff-scale conservation spikes are not a basis for ranking methods.')
    study = []
    for method in METHODS:
        runs = [solve(n, method, benchmark=True) for n in args.grids]
        coarse = solve(args.grids[0], method, history=True)
        widths = np.array([r['h'] for r in runs])
        errors = np.array([r['error'] for r in runs])
        orders = np.log(errors[:-1] / errors[1:]) / np.log(widths[:-1] / widths[1:])
        half = solve(args.grids[-1], method, dt_scale=0.5)
        print(method, 'observed orders:', orders, 'finest errors dt, dt/2:', errors[-1], half['error'], flush=True)
        hist = coarse['history']
        print('  max mass drift:', np.max(abs(hist[:, 4] - hist[0, 4])), 'rate range:', hist[:, 3].min(), hist[:, 3].max(), flush=True)
        if method.startswith('Dissipative') and hist[:, 3].max() > 1e-9:
            raise RuntimeError('Positive dissipative energy/entropy rate.')
        study.append((runs, coarse))

    out = Path.cwd()
    versions = [int(p.stem.rsplit(' v', 1)[1]) for p in out.glob('10.8 final v*.png')
                if p.stem.rsplit(' v', 1)[-1].isdigit()]
    version = max(versions, default=0) + 1
    main_panels = ['error_h', 'error_cpu', 'entropy', 'absolute', 'rate', 'solution', 'mass', 'physical_energy']
    supplementary = ['error_dof', 'cost_dof', 'balance', 'pointwise']
    panels_to_save = [('main', main_panels)]
    if args.supplementary:
        panels_to_save.append(('supplementary', supplementary))
    labels = {
        'error_h': ('Density H-norm error vs mesh spacing', '$h$', '$\\|\\rho_h-\\rho_{exact}\\|_H$'),
        'error_cpu': ('Accuracy vs CPU time', 'Integration CPU time (s)', '$\\|\\rho_h-\\rho_{exact}\\|_H$'),
        'entropy': ('Mathematical entropy', '$t$', '$S_h(t)$'),
        'absolute': ('Absolute mathematical-entropy change', '$t$', '$|S_h(t)-S_h(0)|$'),
        'rate': ('Mathematical-entropy rate', '$t$', '$w^T H r(U)$'),
        'solution': ('Final density: coarse mesh', '$x$', '$\\rho$'),
        'mass': ('Mass conservation error', '$t$', '$M_h(t)-M_h(0)$'),
        'physical_energy': ('Physical total-energy conservation error', '$t$', '$E_h(t)-E_h(0)$'),
        'error_dof': ('Accuracy vs degrees of freedom', 'Independent DOFs', '$\\|\\rho_h-\\rho_{exact}\\|_H$'),
        'cost_dof': ('CPU cost vs degrees of freedom', 'Independent DOFs', 'Integration CPU time (s)'),
        'balance': ('Balance defect: change minus integrated rate', '$t$', 'Balance defect'),
        'pointwise': ('Pointwise density error', '$x$', '$\\rho_h-\\rho_{exact}$'),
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
                elif key == 'entropy':
                    ax.plot(hist[:, 0], hist[:, 1], **kw)
                elif key == 'absolute':
                    drift = abs(hist[:, 1] - hist[0, 1])
                    ax.semilogy(hist[:, 0], np.ma.masked_less_equal(drift, 0), **kw)
                elif key == 'rate':
                    ax.plot(hist[:, 0], hist[:, 3], **kw)
                elif key == 'solution':
                    ax.plot(coarse['x'].ravel(), coarse['u'][:, 0], **kw)
                elif key == 'mass':
                    ax.plot(hist[:, 0], hist[:, 4] - hist[0, 4], **kw)
                elif key == 'physical_energy':
                    ax.plot(hist[:, 0], hist[:, 2] - hist[0, 2], **kw)
                elif key == 'error_dof':
                    ax.loglog(dofs, errors, marker=MARKERS[i], **kw)
                elif key == 'cost_dof':
                    ax.loglog(dofs, cpu, marker=MARKERS[i], **kw)
                    ax.errorbar(dofs, cpu, yerr=spread, fmt='none', ecolor=COLORS[i], capsize=3)
                elif key == 'balance':
                    integral = np.r_[0, np.cumsum(np.diff(hist[:, 0]) * (hist[1:, 3] + hist[:-1, 3]) / 2)]
                    ax.plot(hist[:, 0], hist[:, 1] - hist[0, 1] - integral, **kw)
                elif key == 'pointwise':
                    ax.plot(coarse['x'].ravel(), coarse['u'][:, 0] - coarse['exact'][:, 0], **kw)
            if key == 'error_h':
                widths = np.array([r['h'] for r in study[0][0]])
                anchor = study[0][0][0]['error']
                for order, line in [(2, ':')]:
                    ax.loglog(widths, anchor * (widths / widths[0]) ** order, color='gray', ls=line,
                              label=rf'Reference $h^{order}$', lw=1.3)
            if key == 'solution':
                xx = np.linspace(-1., 1., 1000)
                ax.plot(xx, exact_solution(xx, FINAL_TIME)[:, 0], 'k:', lw=2, label='Exact (dense grid)')
            if key == 'rate':
                ax.axhline(0, color='black', lw=.6)
            title, xlabel, ylabel = labels[key]
            ax.set(title=f'{number}. {title}', xlabel=xlabel, ylabel=ylabel)
            ax.grid(True, which='both', ls=':', alpha=.6)
            ax.legend(fontsize=9)
        for ax in axs.ravel()[len(panels):]:
            ax.set_visible(False)
        fig.suptitle(f'Problem 10.8 | {name} | Euler, t=1\nCoarse grid: {args.grids[0]} | five refinement levels', fontsize=14)
        suffix = '' if name == 'main' else ' supplementary'
        path = out / f'10.8 final{suffix} v{version}.png'
        fig.savefig(path, dpi=200)
        plt.close(fig)
        print('Saved', path)


if __name__ == '__main__':
    main()