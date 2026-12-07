import time
from copy import deepcopy
from typing import cast

import matplotlib.pyplot as plt
import numpy as np
from colab_slam.factor_graph import FactorGraph
from colab_slam.factor_graph.factors import (
    DoubleIntegratorDynamicsFactor,
    DoubleIntegratorPriorFactor,
)
from colab_slam.factor_graph.variables import DoubleIntegratorState
from colab_slam.optim.lm import levenberg_marquardt

TIMESTEPS = 1000
DT = 0.01
DYNAMICS_COVAR = np.diag([0.001, 0.001, 0.005, 0.005]) ** 2


def predict(x, u):
    return x + np.concat([x[2:], u]) * DT + 0.5 * np.concat([u, np.zeros(2)]) * DT**2


def f(x, u, rng: np.random.Generator):
    return predict(x, u) + rng.multivariate_normal(mean=np.zeros(4), cov=DYNAMICS_COVAR)


def main() -> None:
    rng = np.random.default_rng(seed=123)

    x0 = rng.random(4)
    x = x0
    xs = [x0]
    dead_reckoning = [x0]

    controls = rng.uniform(low=-1.0, high=1.0, size=(TIMESTEPS, 2))

    factor_graph = FactorGraph()
    start_var = factor_graph.add_variable(DoubleIntegratorState(inner=np.zeros(4)))
    factor_graph.add_factor(
        DoubleIntegratorPriorFactor(
            prior=DoubleIntegratorState(inner=x0), covariance=np.diag(0.1 * np.ones(4))
        ),
        variables=(start_var,),
    )

    last_var = start_var

    for control in controls:
        x = f(x, control, rng)
        dead_reckoning.append(predict(dead_reckoning[-1], control))
        new_var = factor_graph.add_variable(DoubleIntegratorState(inner=np.zeros(4)))
        factor_graph.add_factor(
            DoubleIntegratorDynamicsFactor(u=control, dt=DT, covariance=DYNAMICS_COVAR),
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
        fun=lambda x: x.residuals_and_jacobian()[0],
        x0=factor_graph,
        jac=lambda x: x.residuals_and_jacobian()[1],
        apply_delta=apply_delta,
    )
    end = time.perf_counter()
    print(f"Took {end - start} seconds to optimize pose graph.")

    true_positions = np.asarray(xs)[:, :2]
    estimated_states = cast(list[DoubleIntegratorState], result.variables)
    estimated_positions = np.stack([state.p for state in estimated_states])
    dead_reckoned_positions = np.asarray(dead_reckoning)[:, :2]

    _, ax = plt.subplots(layout="constrained")
    ax.plot(true_positions[:, 0], true_positions[:, 1], label="Simulated particle")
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
