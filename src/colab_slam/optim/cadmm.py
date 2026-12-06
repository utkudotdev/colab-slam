"""
Solves least squares consensus ADMM problems of the form:

minimize sum_(i=1)^N r_i(x_i)^T r_i(x_i)
subject to distance(x_i, tilde(z)_i) = 0,    i = 1..N

x_i is agent i's copy of a subset of global variables from z.

r_i: R^n -> R^k encodes agent i's own personal objective.
Requires k >> n for least squares to work efficiently (more specifically,
the rank of the jacobian of r_i^T r_i must be at least n).

tilde(z)_i is the subset of global variables from z that agent i needs.
"""

import operator
from collections.abc import Callable

import numpy as np
import numpy.typing as npt
from scipy import sparse

from colab_slam.optim.lm import Jacobian, levenberg_marquardt


def cadmm_x_step[State, Consensus](
    r_i: Callable[[State], npt.NDArray],
    r_i_jac: Callable[[State], Jacobian],
    x_ik: State,
    z_ik: Consensus,
    rho: float,
    *,
    apply_delta: Callable[[State, npt.NDArray], State] = operator.add,
    difference: Callable[[State, Consensus], npt.NDArray] = operator.sub,
    difference_jac: Callable[[State, Consensus], Jacobian] | None = None,
) -> State:
    """
    Minimize `||r_i(x)||^2 + (rho / 2) * ||difference(x, z_ik)||^2` with LM.
    """

    penalty_scale = np.sqrt(rho / 2)

    def x_fun(x: State) -> npt.NDArray:
        local_residual = r_i(x)
        if rho == 0:
            return local_residual

        consensus_residual = difference(x, z_ik)
        return np.concatenate((local_residual, penalty_scale * consensus_residual))

    def x_jac(x: State) -> Jacobian:
        local_jacobian = r_i_jac(x)
        if local_jacobian.ndim == 1:
            local_jacobian = local_jacobian.reshape((1, local_jacobian.shape[0]))
        if rho == 0:
            return local_jacobian

        if difference_jac is None:
            consensus_jacobian = sparse.eye_array(local_jacobian.shape[1], format="csr")
        else:
            consensus_jacobian = difference_jac(x, z_ik)

        weighted_jacobian = penalty_scale * consensus_jacobian
        if sparse.issparse(local_jacobian) or sparse.issparse(weighted_jacobian):
            return sparse.vstack(
                (sparse.csr_array(local_jacobian), sparse.csr_array(weighted_jacobian)),
                format="csr",
            )
        else:
            return np.vstack((local_jacobian, weighted_jacobian))

    return levenberg_marquardt(x_fun, x_ik, x_jac, apply_delta=apply_delta)
