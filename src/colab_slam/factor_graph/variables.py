from dataclasses import dataclass
import numpy.typing as npt
import numpy as np

from colab_slam.factor_graph import Variable


@dataclass
class DoubleIntegratorState(Variable):
    inner: npt.NDArray

    def apply_tangent(self, tangent: npt.NDArray) -> None:
        self.inner += tangent

    @property
    def p(self) -> npt.NDArray:
        return self.inner[:2]

    @property
    def v(self) -> npt.NDArray:
        return self.inner[2:]

    @staticmethod
    def tangent_dim() -> int:
        return 4


class SE2(Variable):
    def __init__(self, *, x: float, y: float, theta: float) -> None:
        self.x = x
        self.y = y
        self.theta = theta

    @property
    def theta(self):
        """Heading in radians, wrapped to [-π, π)."""
        return self._theta

    @theta.setter
    def theta(self, value):
        if not -np.pi <= value < np.pi:
            value %= 2 * np.pi
            if value >= np.pi:
                value -= 2 * np.pi

        self._theta = value

    @property
    def position(self) -> npt.NDArray:
        return np.array([self.x, self.y])

    @staticmethod
    def tangent_dim() -> int:
        return 3

    @staticmethod
    def exp(tangent: npt.NDArray) -> SE2:
        vx, vy, w = tangent

        if np.abs(w) < 1e-6:
            # Taylor series for small omega
            c1 = 1 - w**2 / 6 + w**4 / 120
            c2 = w / 2 - w**3 / 24 + w**5 / 720
        else:
            c1 = np.sin(w) / w
            c2 = (1 - np.cos(w)) / w

        return SE2(
            x=(vx * c1 - vy * c2),
            y=(vx * c2 + vy * c1),
            theta=w,
        )

    def log(self) -> npt.NDArray:
        w = self._theta
        half_w = 0.5 * w

        if np.abs(w) < 1e-6:
            # Taylor series for (w / 2) * cot(w / 2)
            a = 1.0 - w**2 / 12.0 - w**4 / 720.0
        else:
            a = half_w * np.cos(half_w) / np.sin(half_w)

        b = half_w

        vx = a * self.x + b * self.y
        vy = -b * self.x + a * self.y

        return np.array([vx, vy, w])

    @staticmethod
    def left_jacobian(tangent: npt.NDArray) -> npt.NDArray:
        """Map a change in (vx, vy, w) to a left perturbation of exp(tangent)."""
        vx, vy, w = tangent

        # The translation column is c * v - d * R(pi/2) @ v.
        if abs(w) < 1e-2:
            c = w / 6 - w**3 / 120 + w**5 / 5040
            d = 0.5 - w**2 / 24 + w**4 / 720
            a = 1 - w * c
        else:
            a = np.sin(w) / w
            c = (1 - a) / w
            d = 2 * (np.sin(w / 2) / w) ** 2

        b = w * d
        return np.array(
            [
                [a, -b, c * vx + d * vy],
                [b, a, c * vy - d * vx],
                [0.0, 0.0, 1.0],
            ]
        )

    @staticmethod
    def right_jacobian(tangent: npt.NDArray) -> npt.NDArray:
        return SE2.left_jacobian(-tangent)

    @staticmethod
    def inverse_left_jacobian(tangent: npt.NDArray) -> npt.NDArray:
        vx, vy, w = tangent
        half_w = 0.5 * w

        if abs(w) < 1e-2:
            c = w / 12 + w**3 / 720 + w**5 / 30240
            a = 1 - w * c
        else:
            if w % (2 * np.pi) == 0:
                raise ValueError("Singular SE2 Jacobian")

            a = half_w / np.tan(half_w)
            c = (1 - a) / w

        return np.array(
            [
                [a, half_w, c * vx - 0.5 * vy],
                [-half_w, a, c * vy + 0.5 * vx],
                [0.0, 0.0, 1.0],
            ]
        )

    @staticmethod
    def inverse_right_jacobian(tangent: npt.NDArray) -> npt.NDArray:
        return SE2.inverse_left_jacobian(-tangent)

    def inverse(self) -> SE2:
        c = np.cos(self._theta)
        s = np.sin(self._theta)

        return SE2(
            x=-c * self.x - s * self.y,
            y=s * self.x - c * self.y,
            theta=-self._theta,
        )

    def adjoint(self) -> npt.NDArray:
        c = np.cos(self._theta)
        s = np.sin(self._theta)

        return np.array(
            [
                [c, -s, self.y],
                [s, c, -self.x],
                [0.0, 0.0, 1.0],
            ]
        )

    def __matmul__(self, other: SE2) -> SE2:
        return SE2(
            x=other.x * np.cos(self._theta) - other.y * np.sin(self._theta) + self.x,
            y=other.x * np.sin(self._theta) + other.y * np.cos(self._theta) + self.y,
            theta=self._theta + other._theta,
        )

    def boxplus(self, tangent: npt.NDArray) -> SE2:
        return self @ SE2.exp(tangent)

    def apply_tangent(self, tangent: npt.NDArray) -> None:
        result = self @ SE2.exp(tangent)
        self.x = result.x
        self.y = result.y
        self._theta = result._theta
