import numpy.typing as npt
import numpy as np

from colab_slam.factor_graph import Factor
from colab_slam.factor_graph.variables import DoubleIntegratorState


class DoubleIntegratorDynamicsFactor(
    Factor[DoubleIntegratorState, DoubleIntegratorState]
):
    def __init__(self, u: npt.NDArray, dt: float, covariance: npt.NDArray) -> None:
        super().__init__()
        self.u = u
        self.dt = dt
        # Assume diagonal covariance for now.
        self.folded_cov = np.diag(covariance.diagonal() ** -0.5) / np.sqrt(2)

    @staticmethod
    def residual_dim() -> int:
        return 4

    def residuals_and_jacobian(
        self, t0: DoubleIntegratorState, t1: DoubleIntegratorState
    ) -> tuple[npt.NDArray, npt.NDArray]:
        mu = (
            t0.inner
            + np.concat([t0.v, self.u]) * self.dt
            + 0.5 * np.concat([self.u, np.zeros(2)]) * self.dt**2
        )
        res = self.folded_cov @ (t1.inner - mu)

        pos_cov = self.folded_cov[:2, :2]
        vel_cov = self.folded_cov[2:, 2:]
        zero = np.zeros((2, 2))
        jac = np.block(
            [
                [-pos_cov, -self.dt * pos_cov, pos_cov, zero],
                [zero, -vel_cov, zero, vel_cov],
            ]
        )

        return res, jac


class DoubleIntegratorRelativePositionFactor(
    Factor[DoubleIntegratorState, DoubleIntegratorState]
):
    """
    Factor for a relative position measurement of the form
    z = x_2 - x_1 + epsilon, epsilon ~ N(0, sigma)
    """

    def __init__(self, delta: npt.NDArray, covariance: npt.NDArray) -> None:
        super().__init__()
        self.delta = delta
        # Assume diagonal covariance for now.
        self.folded_cov = np.diag(covariance.diagonal() ** -0.5) / np.sqrt(2)

    @staticmethod
    def residual_dim() -> int:
        return 2

    def residuals_and_jacobian(
        self, x0: DoubleIntegratorState, x1: DoubleIntegratorState
    ) -> tuple[npt.NDArray, npt.NDArray]:
        res = self.folded_cov @ (x1.p - x0.p - self.delta)

        pos_cov = self.folded_cov
        zero = np.zeros((2, 2))
        jac = np.block([[-pos_cov, zero, pos_cov, zero]])

        return res, jac


class DoubleIntegratorPriorFactor(Factor[DoubleIntegratorState]):
    def __init__(self, prior: DoubleIntegratorState, covariance: npt.NDArray) -> None:
        super().__init__()
        self.prior = prior
        # Assume diagonal covariance for now.
        self.folded_cov = np.diag(covariance.diagonal() ** -0.5) / np.sqrt(2)

    @staticmethod
    def residual_dim() -> int:
        return 4

    def residuals_and_jacobian(
        self, x0: DoubleIntegratorState
    ) -> tuple[npt.NDArray, npt.NDArray]:
        res = self.folded_cov @ (x0.inner - self.prior.inner)
        return res, self.folded_cov
