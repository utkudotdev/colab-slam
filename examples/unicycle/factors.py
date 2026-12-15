import numpy as np
import numpy.typing as npt

from colab_slam.factor_graph import Factor
from colab_slam.factor_graph.variables import SE2
from dynamics import Control, motion_increment
from variables import Landmark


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


class LandmarkPriorFactor(Factor[Landmark]):
    """Isotropic Gaussian prior on the landmark's world position."""

    def __init__(self, mean: npt.NDArray, std: float) -> None:
        super().__init__()
        if not np.isfinite(std) or std <= 0:
            raise ValueError("Landmark prior standard deviation must be positive and finite")

        self.mean = mean.copy()
        self.jacobian = np.eye(2) / (np.sqrt(2) * std)

    def residuals_and_jacobian(
        self, landmark: Landmark
    ) -> tuple[npt.NDArray, npt.NDArray]:
        residual = self.jacobian @ (landmark.position - self.mean)
        return residual, self.jacobian

    @staticmethod
    def residual_dim() -> int:
        return 2


class LandmarkBearingFactor(Factor[SE2, Landmark]):
    """
    Factor for detecting a landmark at a given bearing relative to the robot.
    Kind of allows you to simulate cameras in 2D.
    """

    def __init__(self, bearing: float, variance: float) -> None:
        super().__init__()
        self.bearing = bearing
        self.weight = 1 / np.sqrt(2 * variance)

    @staticmethod
    def residual_dim() -> int:
        return 1

    def residuals_and_jacobian(
        self, t: SE2, l: Landmark
    ) -> tuple[npt.NDArray, npt.NDArray]:
        dx, dy = l.position - t.position
        range_sq = dx**2 + dy**2

        predicted = np.arctan2(dy, dx) - t.theta
        error = (predicted - self.bearing + np.pi) % (2 * np.pi) - np.pi

        c, s = np.cos(t.theta), np.sin(t.theta)
        rotation = np.array([[c, -s], [s, c]])
        j_landmark = np.array([-dy, dx]) / range_sq

        # We have to do this rotation due to the way apply_tangent works
        j_pose = np.concatenate((-j_landmark @ rotation, [-1.0]))

        residual = self.weight * np.array([error])
        jacobian = self.weight * np.hstack((j_pose, j_landmark))[None, :]

        return residual, jacobian
