import numpy as np
import numpy.typing as npt

from colab_slam.factor_graph import Factor
from colab_slam.factor_graph.variables import SE2
from dynamics import Control, motion_increment


class UnicycleDynamicsFactor(Factor[SE2, SE2]):
    def __init__(self, u: Control, dt: float, covariance: npt.NDArray) -> None:
        super().__init__()
        self.delta = motion_increment(u, dt)
        self.adjoint_delta_inv = self.delta.inverse().adjoint()

        # Assume diagonal covariance for now.
        self.folded_cov = np.diag(1 / np.sqrt(2 * covariance.diagonal()))

    def residuals_and_jacobian(
        self, t0: SE2, t1: SE2
    ) -> tuple[npt.NDArray, npt.NDArray]:
        error = (t1.inverse() @ t0 @ self.delta).log()

        # A right perturbation of t1 becomes a negative left perturbation of the error pose.
        j0 = SE2.inverse_right_jacobian(error) @ self.adjoint_delta_inv
        j1 = -SE2.inverse_left_jacobian(error)

        residual = self.folded_cov @ error
        jacobian = self.folded_cov @ np.hstack((j0, j1))
        return residual, jacobian

    @staticmethod
    def residual_dim() -> int:
        return 3


class UnicyclePriorFactor(Factor[SE2]):
    def __init__(self, prior: SE2, covariance: npt.NDArray) -> None:
        super().__init__()
        self.prior_inv = prior.inverse()
        self.folded_cov = np.diag(1 / np.sqrt(2 * covariance.diagonal()))

    def residuals_and_jacobian(self, t: SE2) -> tuple[npt.NDArray, npt.NDArray]:
        error = (self.prior_inv @ t).log()

        residual = self.folded_cov @ error
        jacobian = self.folded_cov @ SE2.inverse_right_jacobian(error)
        return residual, jacobian

    @staticmethod
    def residual_dim() -> int:
        return 3


class LandmarkBearingFactor(Factor[SE2, npt.NDArray]):
    @staticmethod
    def residual_dim() -> int:
        pass

    def residuals_and_jacobian(
        self, t0: SE2, t1: SE2
    ) -> tuple[npt.NDArray, npt.NDArray]:
        pass
