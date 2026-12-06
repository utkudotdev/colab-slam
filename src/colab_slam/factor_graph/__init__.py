from typing import NewType, Protocol
import numpy.typing as npt


class Factor[*Ts](Protocol):
    def residuals(self, *args: *Ts) -> npt.NDArray: ...

    def jacobian(self, *args: *Ts) -> npt.NDArray: ...


VariableKey = NewType("VariableKey", int)
FactorKey = NewType("FactorKey", int)


class FactorGraph:
    variables: list
    factors: list[Factor]
    factor_edges: list[tuple[VariableKey]]

    def __init__(self) -> None:
        self.variables = []
        self.factors = []
        self.factor_edges = []

    def add_factor(self, factor: Factor, variables: tuple[VariableKey]) -> FactorKey:
        self.factors.append(factor)
        self.factor_edges.append(variables)
        return FactorKey(len(self.factors) - 1)

    def add_variable(self, variable) -> VariableKey:
        self.variables.append(variable)
        return VariableKey(len(self.variables) - 1)
