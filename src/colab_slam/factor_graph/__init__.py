from itertools import accumulate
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
        self._jacobian_indices: tuple[npt.NDArray, npt.NDArray] | None = None

    def add_factor(
        self, factor: Factor, variables: tuple[VariableKey, ...]
    ) -> FactorKey:
        assert len(set(variables)) == len(variables), (
            "A factor cannot reference the same variable more than once."
        )

        self.factors.append(factor)
        self.factor_edges.append(variables)
        self._jacobian_indices = None
        return FactorKey(len(self.factors) - 1)

    def add_variable(self, variable) -> VariableKey:
        self.variables.append(variable)
        self._jacobian_indices = None
        return VariableKey(len(self.variables) - 1)

    def _build_jacobian_indices(self) -> tuple[npt.NDArray, npt.NDArray]:
        widths = (var.tangent_dim() for var in self.variables)
        offsets = list(accumulate(widths, initial=0))
        rows = []
        cols = []
        row = 0

        for factor, keys in zip(self.factors, self.factor_edges, strict=True):
            height = factor.residual_dim()
            columns = []
            for key in keys:
                columns.extend(range(offsets[key], offsets[key + 1]))

            # Match the row-major order of the flattened local Jacobian.
            for r in range(row, row + height):
                rows.extend([r] * len(columns))
            cols.extend(columns * height)
            row += height

        return np.asarray(rows, dtype=np.intp), np.asarray(cols, dtype=np.intp)

    def residuals_and_jacobian(self) -> tuple[npt.NDArray, sparse.sparray]:
        if self._jacobian_indices is None:
            self._jacobian_indices = self._build_jacobian_indices()

        residuals = []
        blocks = []
        for factor, keys in zip(self.factors, self.factor_edges, strict=True):
            residual, block = factor.residuals_and_jacobian(
                *(self.variables[key] for key in keys)
            )

            residuals.append(residual)
            blocks.append(block.ravel())

        res = np.concatenate(residuals, dtype=float) if residuals else np.empty(0)
        data = np.concatenate(blocks, dtype=float) if blocks else np.empty(0)
        shape = (res.size, sum(var.tangent_dim() for var in self.variables))

        jac = sparse.coo_array((data, self._jacobian_indices), shape=shape).tocsr()
        jac.eliminate_zeros()
        return res, jac

    def apply_tangents(self, tangents: npt.NDArray) -> None:
        current_idx = 0
        for var in self.variables:
            var.apply_tangent(tangents[current_idx : current_idx + var.tangent_dim()])
            current_idx += var.tangent_dim()
