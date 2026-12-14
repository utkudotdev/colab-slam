from dataclasses import dataclass

import numpy as np
import pytest
from scipy import sparse

from colab_slam.optim.lm import levenberg_marquardt


def test_lm_solves_rosenbrock_with_additive_updates():
    def evaluate(x):
        residual = np.array([10 * (x[1] - x[0] ** 2), 1 - x[0]])
        jacobian = sparse.csr_array([[-20 * x[0], 10], [-1, 0]])
        return residual, jacobian

    initial = np.array([-1.2, 1.0])
    solution = levenberg_marquardt(evaluate, initial)

    np.testing.assert_allclose(solution, [1.0, 1.0], atol=1e-8)
    np.testing.assert_array_equal(initial, [-1.2, 1.0])


@pytest.mark.parametrize("matrix_type", [sparse.coo_array, sparse.csr_array], ids=["coo", "csr"])
def test_lm_damps_each_coordinate_by_its_squared_column_norm(matrix_type):
    matrix = np.array([[1.0, 2.0], [3.0, -1.0], [0.0, 1.0]]) * [1e-4, 1e4]
    target = np.array([5.0, 1.0, -2.0])
    jacobian = matrix_type(matrix)
    damping = 0.5

    solution = levenberg_marquardt(
        lambda x: (matrix @ x - target, jacobian),
        np.zeros(2),
        initial_damping=damping,
        max_iterations=1,
    )

    normal_matrix = matrix.T @ matrix
    expected_step = np.linalg.solve(
        normal_matrix + damping * np.diag(normal_matrix.diagonal()), matrix.T @ target
    )
    np.testing.assert_allclose(solution, expected_step, rtol=1e-10, atol=0)


def test_lm_solves_an_underdetermined_problem_with_a_sparse_jacobian():
    matrix = sparse.csr_array([[1.0, 2.0, 0.0]])

    def evaluate(x):
        return matrix @ x - 5.0, matrix

    solution = levenberg_marquardt(evaluate, np.zeros(3))

    np.testing.assert_allclose(matrix @ solution - 5.0, 0.0, atol=1e-8)
    assert solution[2] == 0.0


def test_lm_uses_tangent_jacobians_for_an_object_state():
    @dataclass(frozen=True)
    class Heading:
        cosine: float
        sine: float

    def apply_delta(heading, delta):
        assert delta.shape == (1,)
        cosine, sine = np.cos(delta[0]), np.sin(delta[0])
        return Heading(
            heading.cosine * cosine - heading.sine * sine,
            heading.sine * cosine + heading.cosine * sine,
        )

    def evaluate(heading):
        residual = np.array([heading.cosine, heading.sine - 1.0])
        jacobian = sparse.csr_array([[-heading.sine], [heading.cosine]])
        return residual, jacobian

    solution = levenberg_marquardt(
        evaluate, Heading(1.0, 0.0), apply_delta=apply_delta
    )

    assert isinstance(solution, Heading)
    np.testing.assert_allclose([solution.cosine, solution.sine], [0.0, 1.0], atol=1e-8)


def test_lm_retries_an_invalid_trial_without_relinearizing():
    linearized_at = []
    trials_outside_domain = []

    def evaluate(x):
        if x[0] <= 0:
            trials_outside_domain.append(x[0])
            return np.array([np.nan]), sparse.csr_array((1, 1))

        linearized_at.append(x[0])
        return np.log(x), sparse.csr_array([[1 / x[0]]])

    solution = levenberg_marquardt(evaluate, np.array([4.0]))

    assert trials_outside_domain
    assert linearized_at.count(4.0) == 1
    np.testing.assert_allclose(solution, [1.0], atol=1e-8)
