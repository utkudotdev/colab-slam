import time
from copy import copy, deepcopy
from typing import cast

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
import scipy.sparse as sparse

from colab_slam.factor_graph import FactorGraph
from colab_slam.factor_graph.variables import SE2
from colab_slam.optim.cadmm import cadmm_x_step, cadmm_y_step
from colab_slam.optim.lm import levenberg_marquardt
from dynamics import Control, f as predict
from factors import (
    LandmarkBearingFactor,
    LandmarkPriorFactor,
    UnicycleDynamicsFactor,
    UnicyclePriorFactor,
)
from variables import Landmark

TIMESTEPS = 40
DT = 0.25
LANDMARK_PRIOR_STD = 10.0  # meters per axis
LANDMARK_GUESS = np.array([5.0, 1.0])
LANDMARK_POSITION = np.array([6.0, 0.0])
CAMERA_FOV = np.deg2rad(90)
BEARING_STD = np.deg2rad(1)
DYNAMICS_COVAR = np.diag([0.004, 0.001, 0.005]) ** 2
PRIOR_COVAR = np.diag(0.01 * np.ones(3))
NUM_ROBOTS = 3
SEED = 123
MAX_CADMM_ITERS = 20
RHO = 1.0
CONSENSUS_TOL = 1e-3


def f(x: SE2, u: Control, rng: np.random.Generator) -> SE2:
    x = predict(x, u, DT)
    x.apply_tangent(rng.multivariate_normal(mean=np.zeros(3), cov=DYNAMICS_COVAR))
    return x


def apply_delta(x: FactorGraph, res) -> FactorGraph:
    # LM trials only change variables. The factors and graph topology stay fixed.
    x = copy(x)
    x.variables = deepcopy(x.variables)
    x.apply_tangents(res)
    return x


def extract_shared(x: FactorGraph) -> npt.NDArray:
    landmark = next(var for var in x.variables if isinstance(var, Landmark))
    return landmark.position


def extract_shared_jac(x: FactorGraph) -> sparse.sparray:
    widths = [var.tangent_dim() for var in x.variables]
    index = next(i for i, var in enumerate(x.variables) if isinstance(var, Landmark))
    offset = sum(widths[:index])
    rows = np.arange(widths[index])

    return sparse.csr_array(
        (np.ones(len(rows)), (rows, offset + rows)), shape=(len(rows), sum(widths))
    )


def solve_consensus(graphs, z, duals):
    for _ in range(MAX_CADMM_ITERS):
        graphs = [
            cadmm_x_step(
                FactorGraph.residuals_and_jacobian,
                graph,
                z,
                dual,
                rho=RHO,
                apply_delta=apply_delta,
                extract_shared=extract_shared,
                extract_shared_jac=extract_shared_jac,
            )
            for graph, dual in zip(graphs, duals, strict=True)
        ]

        landmarks = np.stack([extract_shared(graph) for graph in graphs])
        previous_z = z
        z = landmarks.mean(axis=0)
        duals = [
            cadmm_y_step(graph, z, dual, rho=RHO, extract_shared=extract_shared)
            for graph, dual in zip(graphs, duals, strict=True)
        ]

        primal = np.linalg.norm(landmarks - z)
        dual_residual = np.sqrt(len(graphs)) * RHO * np.linalg.norm(z - previous_z)
        if max(primal, dual_residual) < CONSENSUS_TOL:
            break

    return graphs, z, duals


def simulate():
    robot_rngs = np.random.default_rng(SEED).spawn(NUM_ROBOTS)
    camera_rngs = [rng.spawn(1)[0] for rng in robot_rngs]
    priors = (
        SE2(x=0.0, y=1.0, theta=0.0),
        SE2(x=12.0, y=-1.0, theta=np.pi),
        SE2(x=0.5, y=-1.2, theta=0.1),
    )
    poses = [
        prior.boxplus(rng.multivariate_normal(np.zeros(3), PRIOR_COVAR))
        for prior, rng in zip(priors, robot_rngs, strict=True)
    ]

    graphs = [FactorGraph() for _ in priors]
    pose_keys = []
    landmark_keys = []
    z = LANDMARK_GUESS.copy()
    duals = [np.zeros_like(z) for _ in graphs]

    for graph, prior in zip(graphs, priors, strict=True):
        key = graph.add_variable(prior)
        graph.add_factor(UnicyclePriorFactor(prior, PRIOR_COVAR), variables=(key,))
        pose_keys.append(key)
        landmark_keys.append(graph.add_variable(Landmark(position=z.copy())))

    lm_graphs = deepcopy(graphs)

    # Split one prior across the summed CADMM objective. Each standalone solve
    # has its own landmark and uses the full prior.
    shared_std = LANDMARK_PRIOR_STD * np.sqrt(NUM_ROBOTS)
    for graph, local, key in zip(graphs, lm_graphs, landmark_keys, strict=True):
        graph.add_factor(LandmarkPriorFactor(LANDMARK_GUESS, shared_std), (key,))
        local.add_factor(
            LandmarkPriorFactor(LANDMARK_GUESS, LANDMARK_PRIOR_STD), (key,)
        )

    actual = np.empty((TIMESTEPS + 1, NUM_ROBOTS, 2))
    estimated = np.empty_like(actual)
    actual[0] = [pose.position for pose in poses]
    estimated[0] = [prior.position for prior in priors]
    lm_positions = np.empty_like(actual)
    lm_positions[0] = estimated[0]
    observed = np.zeros((TIMESTEPS + 1, NUM_ROBOTS), dtype=bool)

    for k in range(1, TIMESTEPS + 1):
        for r in range(NUM_ROBOTS):
            rng = robot_rngs[r]
            control = Control(v=rng.uniform(0.5, 1.5), omega=rng.uniform(-0.1, 0.1))
            poses[r] = f(poses[r], control, rng)
            actual[k, r] = poses[r].position

            dynamics = UnicycleDynamicsFactor(control, DT, DYNAMICS_COVAR)
            observation = None
            dx, dy = LANDMARK_POSITION - poses[r].position
            angle = np.arctan2(dy, dx) - poses[r].theta
            bearing = (angle + np.pi) % (2 * np.pi) - np.pi
            if abs(bearing) <= CAMERA_FOV / 2:
                observed[k, r] = True
                measurement = camera_rngs[r].normal(bearing, BEARING_STD)
                observation = LandmarkBearingFactor(measurement, BEARING_STD**2)

            # Same motion and bearing factors, but each solver predicts from its own pose.
            for graph in (graphs[r], lm_graphs[r]):
                previous = cast(SE2, graph.variables[pose_keys[r]])
                key = graph.add_variable(predict(previous, control, DT))
                graph.add_factor(dynamics, variables=(pose_keys[r], key))
                if observation is not None:
                    graph.add_factor(observation, variables=(key, landmark_keys[r]))

            pose_keys[r] = key
            lm_graphs[r] = levenberg_marquardt(
                FactorGraph.residuals_and_jacobian,
                lm_graphs[r],
                apply_delta=apply_delta,
            )
            lm_positions[k, r] = cast(SE2, lm_graphs[r].variables[key]).position

        # Without new bearings the motion predictions already have zero residual.
        # This is just an optimization to make it a bit faster
        if observed[k].any():
            graphs, z, duals = solve_consensus(graphs, z, duals)

        for r, graph in enumerate(graphs):
            estimated[k, r] = cast(SE2, graph.variables[pose_keys[r]]).position

    return actual, estimated, observed, z, lm_positions


def plot_results(actual, estimated, observed, landmark):
    times = np.arange(len(actual)) * DT
    errors = np.linalg.norm(estimated - actual, axis=2)
    fig, (ax, error_ax) = plt.subplots(2, figsize=(11, 7), layout="constrained")
    fig.suptitle("Two-robot localization with a shared landmark")

    for r in range(NUM_ROBOTS):
        color = f"C{r}"
        name = f"Robot {r + 1}"
        ax.plot(*actual[:, r].T, color=color, label=f"{name} actual")
        ax.plot(*estimated[:, r].T, "--", color=color, label=f"{name} estimate")
        ax.scatter(*actual[0, r], marker="o", color=color)
        ax.scatter(*actual[-1, r], marker="x", color=color)

        for position in actual[observed[:, r], r][::4]:
            ax.plot(*np.stack((position, LANDMARK_POSITION)).T, color=color, alpha=0.15)

        rmse = np.sqrt(np.mean(errors[:, r] ** 2))
        error_ax.plot(
            times, errors[:, r], color=color, label=f"{name} · RMSE {rmse:.2f} m"
        )
        error_ax.scatter(
            times[observed[:, r]], errors[observed[:, r], r], color=color, s=15
        )

    ax.scatter(*LANDMARK_POSITION, color="black", marker="*", s=110, label="Landmark")
    ax.scatter(*landmark, color="C2", marker="+", s=100, label="Estimated landmark")
    ax.set(xlabel="x position (m)", ylabel="y position (m)", aspect="equal")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3)

    error_ax.set(
        title="Position error at each timestep · dots mark bearing observations",
        xlabel="Time (s)",
        ylabel="Position error (m)",
        xlim=(0, times[-1]),
        ylim=(0, None),
    )
    error_ax.legend()
    error_ax.grid(alpha=0.2)


def plot_comparison(actual, estimated, lm_positions):
    times = np.arange(len(actual)) * DT
    fig, axes = plt.subplots(
        NUM_ROBOTS, figsize=(10, 6), sharex=True, sharey=True, layout="constrained"
    )
    fig.suptitle("Position error with and without landmark sharing")

    for positions, name, style in (
        (estimated, "Collaborative CADMM", "-"),
        (lm_positions, "Independent LM", "--"),
    ):
        errors = np.linalg.norm(positions - actual, axis=2)
        for r, ax in enumerate(axes):
            rmse = np.sqrt(np.mean(errors[:, r] ** 2))
            ax.plot(times, errors[:, r], style, label=f"{name} · RMSE {rmse:.3f} m")

    for r, ax in enumerate(axes):
        ax.set(title=f"Robot {r + 1}", ylabel="Position error (m)", xlim=(0, times[-1]))
        ax.set_ylim(bottom=0)
        ax.legend()
        ax.grid(alpha=0.2)

    axes[-1].set_xlabel("Time (s)")


def main() -> None:
    start = time.perf_counter()
    actual, estimated, observed, landmark, lm_positions = simulate()
    print(f"Simulation and estimation took {time.perf_counter() - start:.2f} seconds.")
    print(f"Landmark estimate: {landmark}, actual: {LANDMARK_POSITION}")
    plot_results(actual, estimated, observed, landmark)
    plot_comparison(actual, estimated, lm_positions)
    plt.show()


if __name__ == "__main__":
    main()
