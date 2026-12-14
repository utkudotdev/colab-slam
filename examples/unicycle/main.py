import time
from copy import deepcopy
from typing import cast

import matplotlib.pyplot as plt
import numpy as np
from colab_slam.factor_graph import FactorGraph
from colab_slam.factor_graph.variables import SE2
from colab_slam.optim.lm import levenberg_marquardt
from dynamics import Control, f as predict
from factors import UnicycleDynamicsFactor, UnicyclePriorFactor

TIMESTEPS = 1000
DT = 0.01
DYNAMICS_COVAR = np.diag([0.004, 0.001, 0.005]) ** 2


def f(x: SE2, u: Control, rng: np.random.Generator) -> SE2:
    x = predict(x, u, DT)
    x.apply_tangent(rng.multivariate_normal(mean=np.zeros(3), cov=DYNAMICS_COVAR))
    return x


def main() -> None:
    rng = np.random.default_rng(seed=123)

    x0 = SE2(x=0.0, y=0.0, theta=-np.pi / 2)
    x = x0
    xs = [x0]
    dead_reckoning = [x0]

    controls = [
        Control(v=rng.uniform(0.5, 1.5), omega=rng.uniform(0.0, 0.6))
        for _ in range(TIMESTEPS)
    ]

    factor_graph = FactorGraph()
    start_var = factor_graph.add_variable(SE2(x=0.0, y=0.0, theta=0.0))
    factor_graph.add_factor(
        UnicyclePriorFactor(prior=x0, covariance=np.diag(0.1 * np.ones(3))),
        variables=(start_var,),
    )

    last_var = start_var

    for control in controls:
        x = f(x, control, rng)
        dead_reckoning.append(predict(dead_reckoning[-1], control, DT))
        new_var = factor_graph.add_variable(SE2(x=0.0, y=0.0, theta=0.0))
        factor_graph.add_factor(
            UnicycleDynamicsFactor(u=control, dt=DT, covariance=DYNAMICS_COVAR),
            variables=(last_var, new_var),
        )
        last_var = new_var
        xs.append(x)

    def apply_delta(x: FactorGraph, res) -> FactorGraph:
        x = deepcopy(x)
        x.apply_tangents(res)
        return x

    start = time.perf_counter()
    result = levenberg_marquardt(
        residuals_and_jacobian=FactorGraph.residuals_and_jacobian,
        x0=factor_graph,
        apply_delta=apply_delta,
    )
    end = time.perf_counter()
    print(f"Took {end - start} seconds to optimize pose graph.")

    true_positions = np.stack([state.position for state in xs])
    estimated_states = cast(list[SE2], result.variables)
    estimated_positions = np.stack([state.position for state in estimated_states])
    dead_reckoned_positions = np.stack([state.position for state in dead_reckoning])

    _, ax = plt.subplots(layout="constrained")
    ax.plot(true_positions[:, 0], true_positions[:, 1], label="Simulated unicycle")
    ax.plot(
        estimated_positions[:, 0],
        estimated_positions[:, 1],
        "--",
        linewidth=2.5,
        label="Factor graph estimate",
    )
    ax.plot(
        dead_reckoned_positions[:, 0],
        dead_reckoned_positions[:, 1],
        ":",
        label="Dead reckoning",
    )

    starts = np.stack(
        (true_positions[0], estimated_positions[0], dead_reckoned_positions[0])
    )
    ends = np.stack(
        (true_positions[-1], estimated_positions[-1], dead_reckoned_positions[-1])
    )
    ax.scatter(
        starts[:, 0], starts[:, 1], marker="o", color="black", label="Start", zorder=3
    )
    ax.scatter(ends[:, 0], ends[:, 1], marker="x", color="black", label="End", zorder=3)

    ax.set(xlabel="x position", ylabel="y position", aspect="equal")
    ax.legend()
    plt.show()


if __name__ == "__main__":
    main()
