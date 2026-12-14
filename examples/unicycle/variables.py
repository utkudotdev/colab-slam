from dataclasses import dataclass
from colab_slam.factor_graph import Variable
import numpy.typing as npt


@dataclass
class Landmark(Variable):
    position: npt.NDArray

    @staticmethod
    def tangent_dim() -> int:
        return 2

    def apply_tangent(self, tangent: npt.NDArray) -> None:
        self.position += tangent
