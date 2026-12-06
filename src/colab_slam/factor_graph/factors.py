from colab_slam.factor_graph import Factor
from colab_slam.factor_graph.variables import Se22
import numpy.typing as npt


class ImuFactor(Factor[Se22, Se22]):
    def __init__(self, acceleration: npt.NDArray, gyro: npt.NDArray, dt: float) -> None:
        super().__init__()
        self.acceleration = acceleration
        self.gyro = gyro
        self.dt = dt

    def residual(self, t0: Se22, t1: Se22) -> npt.NDArray:
        pass

    def jacobian(self, t0: Se22, t1: Se22) -> npt.NDArray:
        pass
