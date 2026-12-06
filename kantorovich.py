import numpy as np

from result_io import write_csv

AXIAL_LEFT = (0, 2, 4, 6)
SYMMETRY = (1, 3, 5, 7)


def rk4(rhs, t, state, step):
    a = rhs(t, state)
    b = rhs(t + step / 2, state + step * a / 2)
    c = rhs(t + step / 2, state + step * b / 2)
    d = rhs(t + step, state + step * c)
    return state + step * (a + 2 * b + 2 * c + d) / 6


class Kantorovich:
    def __init__(self, length, harmonic, steps):
        self.length = length
        self.harmonic = harmonic
        self.grid = np.linspace(0, 1, steps + 1)
        self.spans = (length / 2, np.pi / harmonic)
        weights = np.ones(len(self.grid))
        weights[1:-1:2] = 4
        weights[2:-1:2] = 2
        self.weights = weights * (1 / steps) / 3

    def average(self, values):
        return self.weights @ values

    def projected_ode(self, fixed, axis, defect):
        span, frozen_span = self.spans[axis], self.spans[1 - axis]
        factors = fixed.reshape(-1, 2, 4) / frozen_span ** np.arange(4)
        values = factors[:, :, 0]
        second = factors[:, :, 2]
        norms = self.average(values**2)
        if not np.all(np.isfinite(norms)) or np.any(norms < 1e-20):
            raise RuntimeError("The fixed factor has degenerated; retry from a nearby equilibrium")
        a = (0.1, -1.0)
        linear = np.zeros((8, 8))
        quadratic = np.zeros((8, 8, 8))
        linear[[0, 1, 2, 4, 5, 6], [1, 2, 3, 5, 6, 7]] = 1
        for field in range(2):
            offset = 4 * field
            row = offset + 3
            scale = span**4 / (a[field] * norms[field])
            test = values[:, field]
            linear[row, offset] = -scale * a[field] * self.average(second[:, field] ** 2)
            linear[row, offset + 2] = -scale * 2 * a[field] * self.average(
                test * second[:, field]) / span**2
            other = 1 - field
            derivative = 2 if axis == 0 else 0
            weight = self.average(test * factors[:, other, 2 - derivative])
            linear[row, 4 * other + derivative] += scale * 160 * weight / span**derivative
            right_field, bracket = (1, 1.0) if field == 0 else (0, -0.5)
            for dx, dy, multiplier in ((2, 0, 1), (1, 1, -2), (0, 2, 1)):
                integrand = test * factors[:, 0, 2 - dx] * factors[:, right_field, 2 - dy]
                quadratic[row, dx, 4 * right_field + dy] -= (
                    scale * bracket * multiplier * self.average(integrand) / span ** (dx + dy)
                )
        force = -span**4 / (a[0] * norms[0])
        uniform = self.average(values[:, 0])
        shape = np.cos(np.pi * self.grid) if axis == 0 else np.sin(np.pi * self.grid / 2)
        modulated = defect * self.average(values[:, 0] * shape)

        def rhs(t, state, pressure):
            derivative = state @ linear.T
            derivative[..., 3] += (quadratic[3, 2, 4] * state[..., 2] * state[..., 4]
                                   + quadratic[3, 1, 5] * state[..., 1] * state[..., 5]
                                   + quadratic[3, 0, 6] * state[..., 0] * state[..., 6])
            derivative[..., 7] += ((quadratic[7, 2, 0] + quadratic[7, 0, 2])
                                   * state[..., 2] * state[..., 0]
                                   + quadratic[7, 1, 1] * state[..., 1] ** 2)
            shape = np.sin(np.pi * t[..., 0] / 2) if axis == 0 else np.cos(np.pi * t[..., 0])
            derivative[..., 3] += pressure * force * (uniform + modulated * shape)
            return derivative

        return rhs

    def initial(self, pressure):
        if pressure <= 0:
            raise ValueError("The factors at zero pressure need a nonzero continuation seed")
        x = self.grid
        axial = np.empty((len(x), 8))
        for j, scale in enumerate((-pressure / 25600, -pressure / 150)):
            for order in range(4):
                axial[:, 4 * j + order] = scale * (np.pi / 2)**order * np.sin(
                    np.pi * x / 2 + order * np.pi / 2
                )
        angular = np.zeros_like(axial)
        angular[:, [0, 4]] = 1
        return axial, angular

    def uniform_critical(self):
        _, axial, angular, _ = self.equilibrium(1.0)
        wave = np.pi
        steady = angular[0]
        mode = np.zeros((2, 8))
        mode[0, [0, 2]] = [1, -wave**2]
        mode[1, [4, 6]] = [1, -wave**2]

        def block(pressure):
            rhs = self.projected_ode(pressure * axial, 1, 0)
            derivative = rhs(np.zeros((2, 1)), steady + 1e-20j * mode, pressure)
            return wave**4 * np.eye(2) - derivative[:, [3, 7]].imag.T / 1e-20

        low, high = 1.0, 25.0
        sign = np.sign(np.linalg.det(block(low)))
        while np.sign(np.linalg.det(block(high))) == sign:
            low, high = high, high + 25
            if high > 2500:
                raise RuntimeError("No first-harmonic singularity located up to pressure 2500")
        for _ in range(36):
            mid = (low + high) / 2
            if np.sign(np.linalg.det(block(mid))) == sign:
                low = mid
            else:
                high = mid
        pressure = (low + high) / 2
        vector = np.linalg.svd(block(pressure))[2][-1]
        return pressure, pressure * axial, angular, vector / vector[0]

    @staticmethod
    def contrast(angular):
        return (angular[0, 0] - angular[-1, 0]) / (angular[0, 0] + angular[-1, 0])


def save_iterations(path, history):
    write_csv(path, ["iteration", "pressure", "relative_change",
                     "axial_shooting_residual", "angular_shooting_residual"], history)
