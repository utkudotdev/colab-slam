"""
Solves consensus least squares ADMM problems of the form:

minimize sum_(i=1)^N r_i(x_i)^T r_i(x_i)
subject to x_i - tilde(z)_i = 0,    i = 1..N

x_i is agent i's copy of a subset of global variables from z.

r_i: R^n -> R^k encodes agent i's own personal objective.
Requires k >> n for least squares to work efficiently (more specifically,
the rank of the jacobian of r_i^T r_i must be at least n).

f_i is agent i's own personal objective.
tilde(z)_i is the subset of global variables from z that agent i needs.
"""

import numpy as np
import numpy.typing as npt
from typing import Callable, Protocol, cast
import scipy.sparse


class XSolver(Protocol):
    def __call__(
        self,
        fun: Callable[[npt.NDArray], npt.NDArray],
        x0: npt.NDArray,
        jac: Callable[[npt.NDArray], scipy.sparse.sparray],
    ) -> npt.NDArray: ...


def cadmm_x_step(
    r_i: Callable[[npt.NDArray], npt.NDArray],
    r_i_jac: Callable[[npt.NDArray], scipy.sparse.sparray],
    x_ik: npt.NDArray,  # local copy of variable section
    z_ik: npt.NDArray,  # relevant section of global consensus
    x_solver: XSolver,
    rho: float,
) -> npt.NDArray:
    """
    Performs one x-optimization in the consensus ADMM solve. The user is
    responsible for using their own consensus algorithm to update z_ik.
    """

    def x_fun(x):
        return np.concat([r_i(x), np.sqrt(rho / 2) * (x - z_ik)])

    def x_jac(x):
        return cast(
            scipy.sparse.sparray,
            scipy.sparse.vstack(
                [r_i_jac(x), np.sqrt(rho / 2) * scipy.sparse.eye_array(x.shape[0])]
            ),
        )

    x_ikp1 = x_solver(fun=x_fun, x0=x_ik, jac=x_jac)

    return x_ikp1


# Requirements:
# 1. Support arbitrary consensus mechanism
# 2. (Maybe) support global regularization (g(z))?
# 3. Support _partial_ consensus (only maintain parts of x you actually need?)
