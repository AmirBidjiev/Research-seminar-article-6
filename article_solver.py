import argparse
from pathlib import Path

import numpy as np

from kantorovich import AXIAL_LEFT, SYMMETRY, Kantorovich, rk4, save_iterations
from result_io import svg_plot, write_csv


class SingleShooting:
    def __init__(self, steps, spans):
        if steps < 4 or steps % 2:
            raise ValueError("Use an even number of RK4 steps")
        self.grid = np.linspace(0, 1, steps + 1)
        self.middle = steps // 2
        self.step = self.grid[1]
        self.spans = spans
        self.weights = np.ones(steps + 1)
        self.weights[1:-1:2] = 4
        self.weights[2:-1:2] = 2
        self.weights *= self.step / 3

    def integrate(self, rhs, initial, pressure, sample=False):
        directions = np.array([-self.step, self.step])
        increment = directions.reshape((2,) + (1,) * initial.ndim)
        state = np.broadcast_to(initial, (2,) + initial.shape).copy()
        samples = [state] if sample else None
        for i in range(self.middle):
            t = 0.5 + i * increment
            state = rk4(lambda t, z: rhs(t, z, pressure), t, state, increment)
            if sample:
                samples.append(state)
        if not sample:
            return state
        samples = np.stack(samples, axis=1)
        return np.concatenate((samples[0, :0:-1], samples[1]), axis=0)

    def boundary(self, rhs, initial, load, left):
        ends = self.integrate(rhs, initial, load)
        return np.concatenate((ends[0, ..., list(left)].T, ends[1, ..., list(SYMMETRY)].T), axis=-1)

    def solve(self, rhs, guess, left, ratio=None, pressure=None, leading=None):
        if ratio is not None:
            raise ValueError("Article continuation fixes one component of the initial state")
        initial = guess[self.middle].copy()
        span = self.spans[0] if left == AXIAL_LEFT else 1.0
        scale = span ** (np.array((*left, *SYMMETRY)) % 4)

        def residual(state, load):
            if leading is None:
                return self.boundary(rhs, state, load, left) / scale
            samples = self.integrate(rhs, state, load, sample=True)
            index, target = leading
            mean = np.tensordot(self.weights, samples[..., index - index % 4], axes=(0, 0))
            coordinate = state[..., index] / np.pi ** (index % 4) - target * mean
            ends = np.concatenate((samples[0, ..., list(left)].T,
                                   samples[-1, ..., list(SYMMETRY)].T), axis=-1)
            return np.concatenate((ends / scale, coordinate[..., None]), axis=-1)

        error = np.inf
        for iteration in range(6):
            current = residual(initial, pressure)
            error = np.linalg.norm(current, np.inf)
            if error < 1e-8:
                return self.integrate(rhs, initial, pressure, sample=True), pressure, error
            if iteration == 5:
                break
            steps = 1e-7 * np.maximum(1, abs(initial))
            shifts = np.eye(8) * steps[:, None]
            columns = (residual(initial + shifts, pressure)
                       - residual(initial - shifts, pressure)) / (2 * steps[:, None])
            if leading:
                step = 1e-6 * max(1, abs(pressure))
                columns = np.vstack((columns, (residual(initial, pressure + step) - current) / step))
            delta = np.linalg.solve(columns.T, -current)
            for exponent in range(8):
                factor = 0.5**exponent
                trial = initial.copy()
                trial += factor * delta[:8]
                load = pressure + factor * delta[-1] if leading else pressure
                if np.linalg.norm(residual(trial, load), np.inf) < error:
                    initial, pressure = trial, load
                    break
            else:
                break
        if error < 1e-4:
            return self.integrate(rhs, initial, pressure, sample=True), pressure, error
        raise RuntimeError(f"Single shooting did not converge (boundary residual {error:.3g})")


class ArticleModel(Kantorovich):
    def __init__(self, length, harmonic, steps):
        super().__init__(length, harmonic, steps)
        self.shooting = SingleShooting(steps, self.spans)

    def equilibrium(self, pressure, defect=0, seed=None, leading=None):
        h, g = self.initial(pressure) if seed is None else seed
        history = []
        consecutive = 0
        for iteration in range(120):
            previous = h, g, pressure
            h, _, axial_error = self.shooting.solve(
                self.projected_ode(g, 0, defect), h, AXIAL_LEFT, pressure=pressure
            )
            g, pressure, angular_error = self.shooting.solve(
                self.projected_ode(h, 1, defect), g, SYMMETRY, pressure=pressure, leading=leading
            )
            for offset in (0, 4):
                scale = self.average(g[:, offset])
                if not np.isfinite(scale) or abs(scale) < 1e-10:
                    raise RuntimeError("The mean of an angular factor vanished")
                g[:, offset:offset + 4] /= scale
                h[:, offset:offset + 4] *= scale
            scaled_state = [self.shape_state(factors) for factors in (g, previous[1])]
            change = max(
                np.max(abs(h - previous[0])) / max(1, np.max(abs(h))),
                np.max(abs(scaled_state[0] - scaled_state[1])),
                abs(pressure - previous[2]) / max(1, abs(pressure)),
            )
            history.append((iteration + 1, pressure, change, axial_error, angular_error))
            consecutive = consecutive + 1 if change < 5e-7 else 0
            if consecutive == 2:
                return pressure, h, g, history
        raise RuntimeError(f"IGKM failed to converge; last change {change:.3g}")

    def shape_state(self, angular):
        state = angular[self.shooting.middle].reshape(2, 4)
        mean = self.average(angular[:, [0, 4]])
        return (state / mean[:, None] / np.pi ** np.arange(4)).ravel()


class Branching:
    def __init__(self, model):
        self.model = model
        estimate, self.axial, self.angular, _ = model.uniform_critical()
        self.estimate = estimate
        self.state_scale = np.tile(np.pi ** np.arange(4), 2)
        self.boundary_scale = np.tile([np.pi, np.pi**3], 4)
        self.center = self.angular[model.shooting.middle] / self.state_scale
        left, right = 0.99, 1.01
        sign = np.sign(np.linalg.det(self.jacobian(left)))
        if np.sign(np.linalg.det(self.jacobian(right))) == sign:
            raise RuntimeError("The estimated singularity did not bracket a shooting singularity")
        for _ in range(24):
            middle = (left + right) / 2
            if np.sign(np.linalg.det(self.jacobian(middle))) == sign:
                left = middle
            else:
                right = middle
        self.critical = (left + right) / 2
        jacobian = self.jacobian(self.critical)
        self.output, self.singular, inputs = np.linalg.svd(jacobian)
        self.inputs = inputs.T
        d = 1e-5
        load_col = (self.residual(self.center, self.critical + d)
                    - self.residual(self.center, self.critical - d)) / (2 * d)
        augmented = np.column_stack((jacobian, load_col))
        self.augmented_singular = np.linalg.svd(augmented, compute_uv=False)
        if self.augmented_singular[-1] > 1e-6 * self.augmented_singular[0]:
            raise RuntimeError("The augmented shooting matrix did not lose rank")

    def residual(self, state, relative_load):
        equation = self.model.projected_ode(self.axial * relative_load, 1, 0)
        boundary = self.model.shooting.boundary(
            equation, state * self.state_scale, self.estimate * relative_load, SYMMETRY
        )
        return boundary / self.boundary_scale

    def jacobian(self, relative_load):
        shifts = 1e-6 * np.eye(8)
        return ((self.residual(self.center + shifts, relative_load)
                 - self.residual(self.center - shifts, relative_load)) / 2e-6).T

    def reduced(self, angle, radius):
        amplitude = radius * np.cos(angle)
        load = self.critical + radius * np.sin(angle)
        base = self.center + amplitude * self.inputs[:, -1]
        correction = np.zeros(7)
        right = self.inputs[:, :-1]
        left = self.output[:, :-1]
        for _ in range(12):
            initial = base + right @ correction
            residual = self.residual(initial, load)
            part = left.T @ residual
            if np.max(abs(part)) < 2e-10:
                return float(self.output[:, -1] @ residual), initial, load, amplitude
            correction -= part / self.singular[:-1]
        raise RuntimeError("The range equations of the branching system did not converge")

    def roots(self, radius=0.035):
        mesh = np.linspace(0.013, 2 * np.pi + 0.013, 33)
        evaluated = [self.reduced(angle, radius) for angle in mesh]
        roots = []
        for i in range(len(mesh) - 1):
            lo, hi = mesh[i:i + 2]
            flo, fhi = evaluated[i][0], evaluated[i + 1][0]
            if flo * fhi >= 0:
                continue
            for _ in range(26):
                mid = (lo + hi) / 2
                result = self.reduced(mid, radius)
                if result[0] * flo > 0:
                    lo = mid
                else:
                    hi = mid
            _, state, load, amplitude = result
            residual = np.max(abs(self.residual(state, load)))
            if residual > 2e-8:
                raise RuntimeError("A sphere root did not satisfy the Shooting equations")
            roots.append((state, self.estimate * load, amplitude, residual))
        off_stem = [root for root in roots if abs(root[2]) > radius / 2]
        if len(off_stem) != 2 or len(roots) != 4:
            raise RuntimeError(f"Expected two stem and two bifurcating intersections, got {len(roots)}")
        return roots


def primary(model, output, radius):
    branching = Branching(model)
    roots = branching.roots(radius)
    critical = branching.critical * branching.estimate
    states = []
    for state, load, amplitude, shooting_error in roots:
        if abs(amplitude) <= radius / 2:
            states.append((load, amplitude, shooting_error, 0.0, load, None, None))
            continue
        axial = branching.axial * load / branching.estimate
        angular = model.shooting.integrate(
            model.projected_ode(axial, 1, 0), state * branching.state_scale, load, sample=True
        )
        reference = model.shape_state(branching.angular)
        current = model.shape_state(angular)
        index = int(np.argmax(abs(current - reference)))
        refined, axial, angular, log = model.equilibrium(
            load, seed=(axial, angular), leading=(index, current[index])
        )
        states.append((load, amplitude, shooting_error, model.contrast(angular), refined, axial, angular))
    write_csv(output / "sphere_intersections.csv",
              ["sphere_pressure", "null_coordinate", "scaled_boundary_residual",
               "refined_contrast", "refined_pressure"], [row[:5] for row in states])
    write_csv(output / "bifurcation_singular_values.csv",
              ["singular_value", "augmented_singular_value"],
              zip(branching.singular, branching.augmented_singular))

    _, _, _, contrast, load, h, g = max(states, key=lambda row: row[3])
    points = [(0.0, critical, -1), (contrast, load, -1)]
    previous = model.shape_state(branching.angular)
    stride = 0.008
    for _ in range(6):
        state = model.shape_state(g)
        index = int(np.argmax(abs(state - previous)))
        direction = np.sign(state[index] - previous[index])
        previous = state
        for _ in range(7):
            try:
                target = state[index] + stride * direction
                load, h, g, log = model.equilibrium(load, seed=(h, g), leading=(index, target))
                break
            except (RuntimeError, np.linalg.LinAlgError):
                stride /= 2
        else:
            raise RuntimeError("The continuation step is below the available shooting accuracy")
        points.append((model.contrast(g), load, index))
    write_csv(output / "article_case_branch.csv", ["contrast", "pressure", "leading_component"], points)
    save_iterations(output / "article_case_iterations.csv", log)
    print(f"Article geometry: critical pressure {critical:.7f}; {len(roots)} sphere intersections", flush=True)
    return critical, np.array(points)[:, :2]


def verify_stem(model, output):
    load = 100.0
    _, h, g, _ = model.equilibrium(load)
    modes = np.arange(1, 400, 2)
    stiffness = 0.1 * (np.pi * modes / model.length)**4 + 160**2
    exact = np.sum(-4 * load * np.sin(np.pi * modes / 2) / (np.pi * modes * stiffness))
    calculated = h[-1, 0] * g[0, 0]
    error = abs(calculated / exact - 1)
    if error > 2e-5:
        raise RuntimeError(f"The independent axisymmetric check failed: {error:g}")
    write_csv(output / "axisymmetric_check.csv",
              ["pressure", "shooting_midspan_deflection", "sine_series", "relative_error"],
              [(load, calculated, exact, error)])


def own_equilibrium(model, defect, seed=None):
    if seed is not None:
        return model.equilibrium(200.0, defect, seed=seed)
    previous = None
    for pressure in (20, 40, 70, 100, 150, 200):
        if seed is not None:
            seed = seed[0] * (pressure / previous), seed[1]
        pressure, h, g, log = model.equilibrium(pressure, defect, seed=seed)
        seed = h, g
        previous = pressure
    return pressure, h, g, log


def apply_to_pressure_profile(model, output):
    data = []
    curves = []
    states = {}
    for defect in (0.0, 0.001, 0.0025, 0.005):
        pressure, h, g, log = own_equilibrium(model, defect)
        profile = -h[-1, 0] * g[:, 0]
        high, low = np.max(profile), np.min(profile)
        states[defect] = high, (h, g)
        data.append((defect, pressure, high, low, high - low, model.contrast(g)))
        curves.append((defect, profile))
        save_iterations(output / f"profile_{defect:g}_iterations.csv", log)
        print(f"Own pressure profile: modulation={defect * 100:g}%, range={high - low:.8f}", flush=True)
    write_csv(output / "own_example.csv",
              ["modulation", "mean_pressure", "peak_inward_deflection", "min_inward_deflection",
               "deflection_range", "endpoint_contrast"], data)
    write_csv(output / "own_example_profiles.csv", ["angle_from_pressure_peak_rad",
              *[f"deflection_{defect:g}" for defect, _ in curves]], zip(
                  model.grid * model.spans[1], *[profile for _, profile in curves]))
    return data, curves, states


def deflection_threshold(model, output, states=None):
    limit_ratio = 1.2
    low, high = 0.0025, 0.005
    results = {} if states is None else dict(states)

    def peak(defect):
        if defect not in results:
            nearest = min(results, key=lambda x: abs(x - defect), default=None)
            seed = None if nearest is None else results[nearest][1]
            _, h, g, _ = own_equilibrium(model, defect, seed)
            profile_slope = -h[-1, 0] * g[:, 1]
            if np.max(profile_slope) > 1e-7:
                raise RuntimeError("The pressure peak is not the maximum-deflection point")
            results[defect] = np.max(-h[-1, 0] * g[:, 0]), (h, g)
        return results[defect][0]

    baseline = peak(0)
    target = limit_ratio * baseline
    lower_deflection, upper_deflection = peak(low), peak(high)
    if not lower_deflection < target < upper_deflection:
        raise RuntimeError("The chosen modulations do not bracket 20% growth")
    while high - low > 1e-8:
        middle = (low + high) / 2
        candidate = peak(middle)
        if not lower_deflection < candidate < upper_deflection:
            raise RuntimeError("The computed deflection is not monotone inside the bracket")
        if candidate <= target:
            low, lower_deflection = middle, candidate
        else:
            high, upper_deflection = middle, candidate

    write_csv(output / "deflection_threshold.csv",
              ["mean_pressure", "allowable_growth_percent", "baseline_peak", "target_peak",
               "lower_modulation", "upper_modulation", "lower_growth_percent", "upper_growth_percent"],
              [(200, 20, baseline, target, low, high,
                100 * (lower_deflection / baseline - 1), 100 * (upper_deflection / baseline - 1))])
    write_csv(output / "deflection_threshold_trials.csv",
              ["modulation", "peak_midspan_deflection", "growth_percent", "passes"],
              [(defect, value, 100 * (value / baseline - 1), value <= target)
               for defect, (value, _) in sorted(results.items())])
    print(f"20% deflection threshold: [{100 * low:.8f}%, {100 * high:.8f}%]", flush=True)


def draw_summary(path, pressure, branch, model, curves):
    normalized = branch.copy()
    normalized[:, 1] /= pressure
    baseline = [("Основная ветвь", np.array([[0, 0], [0, 1]]), None),
                ("Первичная ветвь", normalized, (0, 1))]
    angles = model.grid * model.spans[1]
    peak = curves[0][1].max()
    applied = [(f"Неоднородность {100 * e:g}%", np.column_stack((angles, values / peak)), None)
               for e, values in curves]
    svg_plot(path, [
        ("Проверка · геометрия статьи L/R = 4", "Окружной контраст прогиба", baseline),
        ("Свой пример · L/R = 3", "Угол от максимума давления, рад", applied),
    ], minimum_loads=(0.9985, None), axis_labels=("Нагрузка λ / λ₀", "Прогиб / прогиб при равномерном давлении"),
        maximum_loads=(1.0003, None), y_decimals=(4, 3))


def load_limit(model, output):
    reference = model.uniform_critical()[0]
    limits = []
    for defect in (0.000025, 0.0001):
        seed = None
        last_load = None
        points = []
        last_state = None
        for fraction in (0.02, 0.16, 0.34, 0.52, 0.70, 0.82, 0.88):
            load = fraction * reference
            if seed is not None:
                seed = seed[0] * load / last_load, seed[1]
                last_state = model.shape_state(seed[1])
            load, h, g, log = model.equilibrium(load, defect, seed=seed)
            seed, last_load = (h, g), load
            points.append((model.contrast(g), load, -1))
        current = model.shape_state(g)
        change = current - last_state
        index = int(np.flatnonzero(abs(change) >= 0.995 * np.max(abs(change)))[0])
        direction = np.sign(change[index])
        past = []
        target = current[index]
        stride = 0.025
        while abs(target - current[index]) < 0.29:
            trial = target + stride * direction
            try:
                load, h, g, log = model.equilibrium(last_load, defect, seed=seed, leading=(index, trial))
            except (RuntimeError, np.linalg.LinAlgError):
                stride /= 2
                if stride < 0.002:
                    raise
                continue
            target = trial
            seed, last_load = (h, g), load
            points.append((model.contrast(g), load, index))
            past.append((target, load, seed))
        pivot = next(i for i in range(1, len(past) - 1) if past[i - 1][1] < past[i][1] > past[i + 1][1])
        lo, hi = sorted((past[pivot - 1][0], past[pivot + 1][0]))
        _, load, seed = past[pivot]

        def pressure_at(target):
            return model.equilibrium(load, defect, seed=seed, leading=(index, target))

        for _ in range(9):
            first, second = (2 * lo + hi) / 3, (lo + 2 * hi) / 3
            if pressure_at(first)[0] > pressure_at(second)[0]:
                hi = second
            else:
                lo = first
        load, _, g, log = pressure_at((lo + hi) / 2)
        limits.append((defect, reference, load, 100 * (1 - load / reference), index))
        save_iterations(output / f"limit_{defect:g}_iterations.csv", log)
        write_csv(output / f"limit_{defect:g}_branch.csv", ["contrast", "pressure", "leading_component"],
                  sorted([*points, (model.contrast(g), load, index)]))
        print(f"Own load limit: modulation={100 * defect:g}%, pressure={load:.6f}", flush=True)
    write_csv(output / "own_load_limits.csv", ["modulation", "uniform_bifurcation_pressure",
              "first_maximum", "reduction_percent", "leading_component"], limits)


def main(output, steps, radius):
    output.mkdir(parents=True, exist_ok=True)
    paper = ArticleModel(length=4, harmonic=5, steps=steps)
    verify_stem(paper, output)
    pressure, branch = primary(paper, output, radius)
    own = ArticleModel(length=3, harmonic=5, steps=steps)
    _, curves, states = apply_to_pressure_profile(own, output)
    deflection_threshold(own, output, states)
    draw_summary(output / "article_and_application.svg", pressure, branch, own, curves)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Pressure case of Gromov (2023), §4: IGKM, shooting, branching, continuation."
    )
    parser.add_argument("--out", type=Path, default=Path("article-results"))
    parser.add_argument("--steps", type=int, default=288, help="even total RK4 steps across the reduced interval")
    parser.add_argument("--sphere-radius", type=float, default=0.035)
    parser.add_argument("--limits", action="store_true", help="also find load limits for the own example")
    parser.add_argument("--threshold-only", action="store_true", help="compute only the 20% deflection threshold")
    args = parser.parse_args()
    if args.threshold_only:
        args.out.mkdir(parents=True, exist_ok=True)
        deflection_threshold(ArticleModel(length=3, harmonic=5, steps=args.steps), args.out)
    else:
        main(args.out, args.steps, args.sphere_radius)
        if args.limits:
            load_limit(ArticleModel(length=3, harmonic=5, steps=args.steps), args.out)

