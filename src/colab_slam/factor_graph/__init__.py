import itertools
from typing import NewType, Protocol

import numpy as np
import numpy.typing as npt
from scipy import sparse


class Factor[*Ts](Protocol):
    @staticmethod
    def residual_dim() -> int: ...

    def residuals_and_jacobian(self, *args: *Ts) -> tuple[npt.NDArray, npt.NDArray]: ...


class Variable(Protocol):
    @staticmethod
    def tangent_dim() -> int: ...

    def apply_tangent(self, tangent: npt.NDArray) -> None: ...


VariableKey = NewType("VariableKey", int)
FactorKey = NewType("FactorKey", int)


class FactorGraph:
    variables: list[Variable]
    factors: list[Factor]
    factor_edges: list[tuple[VariableKey, ...]]

    def __init__(self) -> None:
        self.variables = []
        self.factors = []
        self.factor_edges = []

    def add_factor(
        self, factor: Factor, variables: tuple[VariableKey, ...]
    ) -> FactorKey:
        self.factors.append(factor)
        self.factor_edges.append(variables)
        return FactorKey(len(self.factors) - 1)

    def add_variable(self, variable) -> VariableKey:
        self.variables.append(variable)
        return VariableKey(len(self.variables) - 1)

    def residuals_and_jacobian(self) -> tuple[npt.NDArray, sparse.sparray]:
        tangent_dim_prefix_sum = list(
            itertools.accumulate(
                (var.tangent_dim() for var in self.variables), initial=0
            )
        )

        residual_dim_prefix_sum = list(
            itertools.accumulate(
                (factor.residual_dim() for factor in self.factors), initial=0
            )
        )

        total_tangent_dim = tangent_dim_prefix_sum[-1]
        total_residual_dim = residual_dim_prefix_sum[-1]

        res = np.empty(total_residual_dim)

        jac = sparse.dok_array(
            (total_residual_dim, total_tangent_dim), dtype=np.float64
        )

        for i, factor in enumerate(self.factors):
            factor_res, factor_jac = factor.residuals_and_jacobian(
                *(self.variables[key] for key in self.factor_edges[i])
            )

            res_start_idx = residual_dim_prefix_sum[i]
            res_end_idx = res_start_idx + factor.residual_dim()
            res[res_start_idx:res_end_idx] = factor_res

            var_idx_in_factor = 0

            for key in self.factor_edges[i]:
                variable = self.variables[key]
                var_start_idx = tangent_dim_prefix_sum[key]
                var_end_idx = var_start_idx + variable.tangent_dim()

                jac[res_start_idx:res_end_idx, var_start_idx:var_end_idx] = factor_jac[
                    :, var_idx_in_factor : var_idx_in_factor + variable.tangent_dim()
                ]

                var_idx_in_factor += variable.tangent_dim()

        return res, jac.tocsr()

    def apply_tangents(self, tangents: npt.NDArray) -> None:
        current_idx = 0
        for var in self.variables:
            var.apply_tangent(tangents[current_idx : current_idx + var.tangent_dim()])
            current_idx += var.tangent_dim()
