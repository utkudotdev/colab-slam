from dataclasses import dataclass
import numpy.typing as npt

from colab_slam.factor_graph import Variable


@dataclass
class DoubleIntegratorState(Variable):
    inner: npt.NDArray

    def apply_tangent(self, tangent: npt.NDArray) -> None:
        self.inner += tangent

    @property
    def p(self) -> npt.NDArray:
        return self.inner[:2]

    @property
    def v(self) -> npt.NDArray:
        return self.inner[2:]

    @staticmethod
    def tangent_dim() -> int:
        return 4
