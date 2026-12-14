from dataclasses import dataclass
from colab_slam.factor_graph.variables import SE2
import numpy as np


@dataclass
class Control:
    v: float
    omega: float


def motion_increment(u: Control, dt: float) -> SE2:
    tangent = np.array([u.v, 0.0, u.omega]) * dt
    return SE2.exp(tangent)


def f(x: SE2, u: Control, dt: float) -> SE2:
    return x @ motion_increment(u, dt)
