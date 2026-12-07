"""
Solves least squares consensus ADMM problems of the form:

minimize sum_(i=1)^N r_i(x_i)^T r_i(x_i)
subject to P_i(x_i) = z_i,    i = 1..N

x_i is agent i's local state and r_i maps it to a vector of residuals.
z_i is the slice of the global consensus vector relevant to agent i.

All shared variables are assumed to be vector-valued and cannot live on
a more general manifold. P_i maps x_i to a vector of shared variables in
the same order as z_i.

For each iteration, run every agent's x step, compute consensus from the
updated shared vectors, then run every agent's y step. For one agent, with
`consensus` providing its slice of the new average, the updates are
```
for _ in range(...):
    x_k = cadmm_x_step(
        r, r_jac, x_k, z_k, y_k, rho=rho, extract_shared=P, extract_shared_jac=P_jac
    )
    z_k = consensus(P(x_k))
    y_k = cadmm_y_step(x_k, z_k, y_k, rho=rho, extract_shared=P)
```
"""

import operator
from collections.abc import Callable

import numpy as np
import numpy.typing as npt
from scipy import sparse

from colab_slam.optim.lm import levenberg_marquardt


def cadmm_x_step[State](
    r_i: Callable[[State], npt.NDArray],
    r_i_jac: Callable[[State], sparse.sparray],
    x_ik: State,
    z_ik: npt.NDArray,
    y_ik: npt.NDArray,
    *,
    rho: float,
    apply_delta: Callable[[State, npt.NDArray], State] = operator.add,
    extract_shared: Callable[[State], npt.NDArray] = np.asarray,
    extract_shared_jac: Callable[[State], sparse.sparray | npt.NDArray] | None = None,
) -> State:
    """
    Minimize the local augmented Lagrangian with LM.

    For `d(x) = extract_shared(x) - z_ik`, the objective is
    `||r_i(x)||^2 + y_ik @ d(x) + (rho / 2) * ||d(x)||^2`.
    Initialize `y_ik` with a zero vector of the same shape as `z_ik`.

    By default the entire state vector is shared. For a custom extractor,
    `extract_shared_jac(x)` gives its Jacobian with respect to the increment
    in `apply_delta(x, delta)`, evaluated at `delta = 0`.
    """

    penalty_scale = np.sqrt(rho / 2)
    if rho == 0 and y_ik.any():
        raise ValueError("A nonzero dual variable requires a positive rho.")
    if rho != 0 and extract_shared is not np.asarray and extract_shared_jac is None:
        raise ValueError("A custom extract_shared requires extract_shared_jac.")

    # Completing the square makes the dual term part of the LM residual.
    dual_shift = 0.0 if rho == 0 else y_ik / rho

    def x_fun(x: State) -> npt.NDArray:
        local_residual = r_i(x)
        if rho == 0:
            return local_residual

        consensus_residual = extract_shared(x) - z_ik
        return np.concatenate(
            (local_residual, penalty_scale * (consensus_residual + dual_shift))
        )

    def x_jac(x: State) -> sparse.csr_array:
        local_jacobian = sparse.csr_array(r_i_jac(x))
        if local_jacobian.ndim == 1:
            local_jacobian = local_jacobian.reshape((1, local_jacobian.shape[0]))
        if rho == 0:
            return local_jacobian

        if extract_shared_jac is None:
            consensus_jacobian = sparse.eye_array(local_jacobian.shape[1], format="csr")
        else:
            consensus_jacobian = sparse.csr_array(extract_shared_jac(x))
            if consensus_jacobian.ndim == 1:
                consensus_jacobian = consensus_jacobian.reshape(
                    (1, consensus_jacobian.shape[0])
                )

        return sparse.vstack(
            (local_jacobian, penalty_scale * consensus_jacobian), format="csr"
        )

    return levenberg_marquardt(x_fun, x_ik, x_jac, apply_delta=apply_delta)


def cadmm_y_step[State](
    x_ik1: State,
    z_ik1: npt.NDArray,
    y_ik: npt.NDArray,
    *,
    rho: float,
    extract_shared: Callable[[State], npt.NDArray] = np.asarray,
) -> npt.NDArray:
    """Update the local dual variable using the new state and consensus slice."""
    return y_ik + rho * (extract_shared(x_ik1) - z_ik1)
