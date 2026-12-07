import numpy as np
import scipy.sparse

from colab_slam.optim.cadmm import cadmm_x_step, cadmm_y_step


def test_basic_least_squares():
    def r(x):
        return x - np.array([1.0, 2.0, 3.0])

    def r_jac(_):
        return scipy.sparse.eye_array(3)

    x_0 = np.array([3.0, -1.0, 5.0])
    x_k = x_0
    z_k = x_0
    y_k = np.zeros_like(x_k)
    rho = 0.1

    for _ in range(100):
        x_k = cadmm_x_step(r, r_jac, x_k, z_k, y_k, rho=rho)
        z_k = x_k
        y_k = cadmm_y_step(x_k, z_k, y_k, rho=rho)

    assert np.allclose(z_k, np.array([1.0, 2.0, 3.0]))


def test_distributed_least_squares():
    def r1(x1):
        return x1 - np.array([1.0, 2.0])

    def r1_jac(_):
        return scipy.sparse.eye_array(2)

    def r2(x2):
        return x2 - np.array([5.0, 6.0])

    def r2_jac(_):
        return scipy.sparse.eye_array(2)

    x_10 = np.array([3.0, -1.0])
    x_1k = x_10
    x_20 = np.array([-10.0, 4.0])
    x_2k = x_20

    z_k = np.zeros(4)
    y_1k = np.zeros_like(x_1k)
    y_2k = np.zeros_like(x_2k)
    rho = 0.1

    for _ in range(100):
        x_1k = cadmm_x_step(r1, r1_jac, x_1k, z_k[:2], y_1k, rho=rho)
        x_2k = cadmm_x_step(r2, r2_jac, x_2k, z_k[2:], y_2k, rho=rho)
        z_k = np.concatenate([x_1k, x_2k])
        y_1k = cadmm_y_step(x_1k, z_k[:2], y_1k, rho=rho)
        y_2k = cadmm_y_step(x_2k, z_k[2:], y_2k, rho=rho)

    assert np.allclose(z_k, np.array([1.0, 2.0, 5.0, 6.0]))


def test_coupled_distributed_least_squares():
    # Take three points, p1, p2, p3.
    # Add costs for:
    # * p1 = (0, 0)
    # * dist(p1, p2) = 5
    # * dist(p2, p3) = 3
    # * p3 = (4, 2)

    d12 = 5
    d23 = 3
    p1_goal = np.array([0.0, 0.0])
    p3_goal = np.array([4.0, 2.0])

    def distance_jac(delta):
        distance = np.linalg.norm(delta)
        if distance == 0.0:
            return np.zeros_like(delta)
        return delta / distance

    def r1(x1):
        p1, p2 = x1[:2], x1[2:]
        distance_error = np.linalg.norm(p1 - p2) - d12
        return np.concatenate(([distance_error], p1 - p1_goal))

    def r1_jac(x1):
        p1, p2 = x1[:2], x1[2:]
        dx, dy = distance_jac(p1 - p2)
        return scipy.sparse.csr_array(
            [
                [dx, dy, -dx, -dy],
                [1, 0, 0, 0],
                [0, 1, 0, 0],
            ]
        )

    def r2(x2):
        p2, p3 = x2[:2], x2[2:]
        delta = p2 - p3
        return np.array([np.linalg.norm(delta) - d23])

    def r2_jac(x2):
        p2, p3 = x2[:2], x2[2:]
        dx, dy = distance_jac(p2 - p3)
        return scipy.sparse.csr_array([[dx, dy, -dx, -dy]])

    def r3(x3):
        return x3 - p3_goal

    def r3_jac(_):
        return scipy.sparse.eye_array(2)

    rng = np.random.default_rng(seed=10)
    x_10 = rng.random(4)
    x_1k = x_10
    x_20 = rng.random(4)
    x_2k = x_20
    x_30 = rng.random(2)
    x_3k = x_30

    def extract_shared_1(x1):
        return x1[2:]

    shared_1_jac = scipy.sparse.eye_array(4, format="csr")[2:]

    def consensus(x1, x2, x3):
        p2_avg = (extract_shared_1(x1) + x2[:2]) / 2
        p3_avg = (x2[2:] + x3) / 2
        return np.concatenate([p2_avg, p3_avg])

    z_k = consensus(x_1k, x_2k, x_3k)
    y_1k = np.zeros_like(extract_shared_1(x_1k))
    y_2k = np.zeros_like(x_2k)
    y_3k = np.zeros_like(x_3k)
    rho = 1.0

    for _ in range(100):
        x_1k = cadmm_x_step(
            r1,
            r1_jac,
            x_1k,
            z_k[:2],
            y_1k,
            rho=rho,
            extract_shared=extract_shared_1,
            extract_shared_jac=lambda _: shared_1_jac,
        )
        x_2k = cadmm_x_step(r2, r2_jac, x_2k, z_k, y_2k, rho=rho)
        x_3k = cadmm_x_step(r3, r3_jac, x_3k, z_k[2:], y_3k, rho=rho)

        z_k = consensus(x_1k, x_2k, x_3k)

        y_1k = cadmm_y_step(
            x_1k, z_k[:2], y_1k, rho=rho, extract_shared=extract_shared_1
        )
        y_2k = cadmm_y_step(x_2k, z_k, y_2k, rho=rho)
        y_3k = cadmm_y_step(x_3k, z_k[2:], y_3k, rho=rho)

    p1 = x_1k[:2]
    p2 = z_k[:2]
    p3 = z_k[2:]

    assert np.allclose(p1, p1_goal, rtol=1e-3, atol=1e-5)
    assert np.allclose(np.linalg.norm(p1 - p2), d12, rtol=1e-3)
    assert np.allclose(np.linalg.norm(p2 - p3), d23, rtol=1e-3)
    assert np.allclose(p3, p3_goal, rtol=1e-3)
