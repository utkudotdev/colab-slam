"""Levenberg–Marquardt for least-squares problems with custom state updates."""

import operator
from collections.abc import Callable

import numpy as np
import numpy.typing as npt
from scipy import sparse
from scipy.sparse.linalg import splu


def levenberg_marquardt[State](
    residuals_and_jacobian: Callable[[State], tuple[npt.NDArray, sparse.sparray]],
    x0: State,
    *,
    apply_delta: Callable[[State, npt.NDArray], State] = operator.add,
    max_iterations: int = 100,
    initial_damping: float = 1e-3,
    gradient_tolerance: float = 1e-8,
    step_tolerance: float = 1e-10,
) -> State:
    """
    Minimize `||r(x)||^2`. The callback returns the residual vector and its
    sparse Jacobian with respect to the increment in `apply_delta(x, delta)`
    at `delta = 0`. Each trial is evaluated once, including rejected trials.

    Solve the column-scaled, damped normal equations with sparse LU.
    """
    x = x0
    residual, jacobian = residuals_and_jacobian(x)
    residual = np.asarray(residual, dtype=float)

    damping = initial_damping
    normal_matrix = None

    for _ in range(max_iterations):
        if normal_matrix is None:
            jacobian = sparse.csr_array(jacobian, dtype=float)
            assert jacobian.ndim == 2
            assert jacobian.shape[0] == residual.size

            gradient = jacobian.T @ residual
            if np.max(np.abs(gradient)) <= gradient_tolerance:
                break

            scaled_jacobian, column_scale = _scale_jacobian(jacobian)
            normal_matrix = (scaled_jacobian.T @ scaled_jacobian).tocsc()
            rhs = -(scaled_jacobian.T @ residual)
            identity = sparse.eye_array(normal_matrix.shape[0], format="csc")

        damped_matrix = normal_matrix + damping * identity
        scaled_step = splu(damped_matrix).solve(rhs)
        delta = scaled_step / column_scale
        trial = apply_delta(x, delta)

        trial_residual, trial_jacobian = residuals_and_jacobian(trial)
        trial_residual = np.asarray(trial_residual, dtype=float)
        assert trial_residual.shape == residual.shape

        if np.all(np.isfinite(trial_residual)):
            # Source for damping update rule: https://en.wikipedia.org/wiki/Levenberg%E2%80%93Marquardt_algorithm#Choice_of_damping_parameter
            actual_reduction = (
                0.5 * (residual - trial_residual) @ (residual + trial_residual)
            )
            if actual_reduction > 0:
                x = trial
                residual, jacobian = trial_residual, trial_jacobian
                normal_matrix = None
                damping /= 3
                if np.linalg.norm(delta) <= step_tolerance:
                    break
                continue

        # Retry from the same state and reuse its linearization.
        damping *= 2

    return x


def _scale_jacobian(
    jacobian: sparse.csr_array,
) -> tuple[sparse.csr_array, npt.NDArray]:
    """Scale the columns so identity damping in the solve gives diagonal damping."""
    column_norms = sparse.linalg.norm(jacobian, axis=0)
    column_scale = np.where(column_norms == 0, 1.0, column_norms)
    scaled_jacobian = jacobian.multiply(1 / column_scale).tocsr()

    return scaled_jacobian, column_scale
