"""Levenberg–Marquardt for least-squares problems with custom state updates."""

import operator
from collections.abc import Callable

import numpy as np
import numpy.typing as npt
from scipy import sparse
from scipy.sparse.linalg import lsmr


type Jacobian = npt.NDArray | sparse.sparray | sparse.spmatrix


def levenberg_marquardt[State](
    fun: Callable[[State], npt.NDArray],
    x0: State,
    jac: Callable[[State], Jacobian],
    *,
    apply_delta: Callable[[State, npt.NDArray], State] = operator.add,
    max_iterations: int = 100,
    initial_damping: float = 1e-3,
    gradient_tolerance: float = 1e-8,
    step_tolerance: float = 1e-10,
) -> State:
    """
    Minimize `||fun(x)||^2`. `apply_delta` can be used for custom increment operations,
    such as when optimizing over manifolds.
    """
    x = x0
    residual = np.asarray(fun(x), dtype=float)

    damping = initial_damping
    jacobian = None

    for _ in range(max_iterations):
        if jacobian is None:
            raw_jacobian = jac(x)
            jacobian = (
                sparse.csr_array(raw_jacobian, dtype=float)
                if sparse.issparse(raw_jacobian)
                else np.asarray(raw_jacobian, dtype=float)
            )
            assert jacobian.ndim == 2
            assert jacobian.shape[0] == residual.size

            gradient = jacobian.T @ residual
            if np.max(np.abs(gradient)) <= gradient_tolerance:
                break

            scaled_jacobian, column_scale = _scale_jacobian(jacobian)

        delta = _damped_step(scaled_jacobian, residual, damping) / column_scale
        trial = apply_delta(x, delta)
        trial_residual = np.asarray(fun(trial), dtype=float)
        assert trial_residual.shape == residual.shape

        if np.all(np.isfinite(trial_residual)):
            # Source for damping update rule: https://en.wikipedia.org/wiki/Levenberg%E2%80%93Marquardt_algorithm#Choice_of_damping_parameter
            actual_reduction = (
                0.5 * (residual - trial_residual) @ (residual + trial_residual)
            )
            if actual_reduction > 0:
                x, residual = trial, trial_residual
                jacobian = None
                damping /= 3
                if np.linalg.norm(delta) <= step_tolerance:
                    break
                continue

        # Retry from the same state and reuse its linearization.
        damping *= 2

    return x


def _scale_jacobian(
    jacobian: npt.NDArray | sparse.csr_array,
) -> tuple[npt.NDArray | sparse.csr_array, npt.NDArray]:
    """Scale the columns so identity damping in the solve gives diagonal damping."""
    if isinstance(jacobian, sparse.csr_array):
        column_norms = sparse.linalg.norm(jacobian, axis=0)
    else:
        column_norms = np.linalg.norm(jacobian, axis=0)

    column_scale = np.where(column_norms == 0, 1.0, column_norms)
    if isinstance(jacobian, sparse.csr_array):
        scaled_jacobian = jacobian.multiply(1 / column_scale).tocsr()
    else:
        scaled_jacobian = jacobian / column_scale

    return scaled_jacobian, column_scale


def _damped_step(
    jacobian: npt.NDArray | sparse.csr_array,
    residual: npt.NDArray,
    damping: float,
) -> npt.NDArray:
    """Minimize the linearized residual plus a quadratic penalty on the step."""
    root_damping = np.sqrt(damping)
    if isinstance(jacobian, sparse.csr_array):
        return lsmr(jacobian, -residual, damp=root_damping, atol=1e-12, btol=1e-12)[0]

    dimension = jacobian.shape[1]
    system = np.vstack((jacobian, root_damping * np.eye(dimension)))
    target = np.concatenate((-residual, np.zeros(dimension)))
    return np.linalg.lstsq(system, target, rcond=None)[0]
