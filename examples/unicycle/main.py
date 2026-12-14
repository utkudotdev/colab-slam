import time
from copy import deepcopy
from typing import cast

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation
from matplotlib.patches import Wedge
from colab_slam.factor_graph import FactorGraph
from colab_slam.factor_graph.variables import SE2
from colab_slam.optim.lm import levenberg_marquardt
from dynamics import Control, f as predict
from factors import LandmarkBearingFactor, UnicycleDynamicsFactor, UnicyclePriorFactor
from variables import Landmark

TIMESTEPS = 1000
DT = 0.01
LANDMARK_POSITION = np.array([6.0, 1.5])
CAMERA_FOV = np.deg2rad(90)
BEARING_STD = np.deg2rad(1)
DYNAMICS_COVAR = np.diag([0.004, 0.001, 0.005]) ** 2


def f(x: SE2, u: Control, rng: np.random.Generator) -> SE2:
    x = predict(x, u, DT)
    x.apply_tangent(rng.multivariate_normal(mean=np.zeros(3), cov=DYNAMICS_COVAR))
    return x


def animate_trajectory(
    poses: list[SE2],
    estimated: np.ndarray,
    dead_reckoned: np.ndarray,
    visible: np.ndarray,
) -> FuncAnimation:
    positions = np.stack([pose.position for pose in poses])
    points = np.vstack((positions, estimated, dead_reckoned, LANDMARK_POSITION))
    xmin, ymin = points.min(axis=0) - 0.6
    xmax, ymax = points.max(axis=0) + 0.6

    fig, ax = plt.subplots(figsize=(10, 4.5), layout="constrained")
    ax.set(xlim=(xmin, xmax), ylim=(ymin, ymax), aspect="equal")
    ax.set(xlabel="x position (m)", ylabel="y position (m)")
    (truth,) = ax.plot([], [], label="Simulated unicycle")
    (estimate,) = ax.plot([], [], "--", linewidth=2.5, label="Factor graph estimate")
    (odometry,) = ax.plot([], [], ":", label="Dead reckoning")
    ax.scatter(*LANDMARK_POSITION, marker="*", s=140, color="C0", label="Landmark")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=4)

    # Extend the angular field of view beyond the plot without imposing a range limit.
    radius = np.hypot(xmax - xmin, ymax - ymin)
    camera = Wedge(positions[0], radius, 0, 0, color="C0", alpha=0.09, zorder=0)
    ax.add_patch(camera)
    (sight,) = ax.plot([], [], color="C0", alpha=0.6)
    (robot,) = ax.plot([], [], color="C0", markersize=16, zorder=4)
    status = ax.text(0.02, 0.94, "", transform=ax.transAxes, va="top")

    def update(i: int):
        truth.set_data(*positions[: i + 1].T)
        estimate.set_data(*estimated[: i + 1].T)
        odometry.set_data(*dead_reckoned[: i + 1].T)

        pose = poses[i]
        robot.set_data([pose.x], [pose.y])
        robot.set_marker((3, 0, np.degrees(pose.theta) - 90))
        camera.set_center(positions[i])
        camera.set_theta1(np.degrees(pose.theta - CAMERA_FOV / 2))
        camera.set_theta2(np.degrees(pose.theta + CAMERA_FOV / 2))

        sight.set_data(*np.stack((positions[i], LANDMARK_POSITION)).T)
        sight.set_visible(visible[i])
        state = "in view" if visible[i] else "out of view"
        status.set_text(f"{i * DT:.2f} s    Landmark {state}")
        return camera, truth, estimate, odometry, sight, robot, status

    stride = 4
    frames = [*range(0, len(poses) - 1, stride), len(poses) - 1]
    return FuncAnimation(
        fig,
        update,
        frames=frames,
        interval=1000 * DT * stride,
        repeat_delay=1000,
        blit=fig.canvas.supports_blit,
    )


def main() -> None:
    rng = np.random.default_rng(seed=123)
    camera_rng = np.random.default_rng(seed=124)
    visible = np.zeros(TIMESTEPS + 1, dtype=bool)

    x0 = SE2(x=0.0, y=0.0, theta=0.0)
    x = x0
    xs = [x0]
    dead_reckoning = [x0]

    controls = [
        Control(v=rng.uniform(0.5, 1.5), omega=rng.uniform(-0.1, 0.1))
        for _ in range(TIMESTEPS)
    ]

    factor_graph = FactorGraph()
    start_var = factor_graph.add_variable(SE2(x=0.0, y=0.0, theta=0.0))
    factor_graph.add_factor(
        UnicyclePriorFactor(prior=x0, covariance=np.diag(0.1 * np.ones(3))),
        variables=(start_var,),
    )

    landmark_var = factor_graph.add_variable(Landmark(position=np.array([5.0, 1.0])))
    pose_vars = [start_var]

    for control in controls:
        x = f(x, control, rng)
        dead_reckoning.append(predict(dead_reckoning[-1], control, DT))
        new_var = factor_graph.add_variable(deepcopy(dead_reckoning[-1]))
        factor_graph.add_factor(
            UnicycleDynamicsFactor(u=control, dt=DT, covariance=DYNAMICS_COVAR),
            variables=(pose_vars[-1], new_var),
        )
        pose_vars.append(new_var)
        xs.append(x)

    for i, (pose, key) in enumerate(zip(xs, pose_vars, strict=True)):
        dx, dy = LANDMARK_POSITION - pose.position
        angle = np.arctan2(dy, dx) - pose.theta
        bearing = (angle + np.pi) % (2 * np.pi) - np.pi
        if abs(bearing) > CAMERA_FOV / 2:
            continue

        visible[i] = True
        measurement = camera_rng.normal(bearing, BEARING_STD)
        factor_graph.add_factor(
            LandmarkBearingFactor(bearing=measurement, variance=BEARING_STD**2),
            variables=(key, landmark_var),
        )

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
    estimated_states = [cast(SE2, result.variables[key]) for key in pose_vars]
    estimated_landmark = cast(Landmark, result.variables[landmark_var])
    estimated_positions = np.stack([state.position for state in estimated_states])
    dead_reckoned_positions = np.stack([state.position for state in dead_reckoning])

    _, (ax, error_ax) = plt.subplots(2, figsize=(10, 7), layout="constrained")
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

    for position in true_positions[visible][::50]:
        ax.plot(*np.stack((position, LANDMARK_POSITION)).T, color="C0", alpha=0.2)

    ax.scatter(*LANDMARK_POSITION, marker="*", s=120, color="C0", label="Landmark")
    ax.scatter(
        *estimated_landmark.position,
        marker="+",
        s=100,
        color="C1",
        label="Estimated landmark",
    )

    ax.set(xlabel="x position (m)", ylabel="y position (m)", aspect="equal")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=4)

    times = np.arange(TIMESTEPS + 1) * DT
    estimated_error = np.linalg.norm(estimated_positions - true_positions, axis=1)
    dead_reckoning_error = np.linalg.norm(
        dead_reckoned_positions - true_positions, axis=1
    )

    error_ax.fill_between(
        times,
        0,
        1,
        where=visible,
        transform=error_ax.get_xaxis_transform(),
        color="C0",
        alpha=0.1,
        label="Landmark in view",
    )
    error_ax.plot(times, estimated_error, "--", color="C1", label="Factor graph estimate")
    error_ax.plot(times, dead_reckoning_error, ":", color="C2", label="Dead reckoning")
    error_ax.set(xlabel="Time (s)", ylabel="Position error (m)", xlim=(0, times[-1]))
    error_ax.legend()

    # Keep the animation alive while both windows are open.
    _animation = animate_trajectory(
        xs, estimated_positions, dead_reckoned_positions, visible
    )
    plt.show()


if __name__ == "__main__":
    main()
