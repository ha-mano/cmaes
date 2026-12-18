from __future__ import annotations

import numpy as np

from typing import Any
from typing import Callable
from typing import NamedTuple

from cmaes import CMA
from cmaes import CMAwM


class Scenario(NamedTuple):
    name: str
    create_optimizer: Callable[[], Any]
    objective: Callable[[np.ndarray], float]


class Algorithm(NamedTuple):
    scenarios: list[Scenario]
    # Names of the arrays returned by ask().
    # The first one is evaluated, and the last one is told.
    ask_names: list[str]
    # Return the mean vector, the step size, and the covariance matrix.
    get_params: Callable[[Any], tuple[np.ndarray, float, np.ndarray]]


def ellipsoid(x: np.ndarray) -> float:
    n = len(x)
    return sum([(1000 ** (i / (n - 1)) * x[i]) ** 2 for i in range(n)])


def ellipsoid_onemax(x: np.ndarray, n_zdim: int) -> float:
    n = len(x)
    n_rdim = n - n_zdim
    r = 10
    ellipsoid = sum([(1000 ** (i / (n_rdim - 1)) * x[i]) ** 2 for i in range(n_rdim)])
    onemax = n_zdim - (0.0 < x[(n - n_zdim) :]).sum()
    return ellipsoid + r * onemax


# Eigenvectors of a covariance matrix with repeated eigenvalues, such as the identity
# matrix, are not unique. Since solutions are sampled along the eigenvectors, even a
# rounding error would change the solutions completely. Distinct eigenvalues avoid this.
def _create_cov(dim: int) -> np.ndarray:
    return np.diag(np.linspace(0.5, 1.5, dim))


# Based on examples/ellipsoid_function.py.
def _create_cma_ellipsoid() -> CMA:
    dim = 40
    return CMA(mean=3 * np.ones(dim), sigma=2.0, seed=0, cov=_create_cov(dim))


# Bounds are added to the above so that both resampling and repair are performed.
def _create_cma_bounded_ellipsoid() -> CMA:
    dim = 40
    bounds = np.tile([-5.0, 5.0], (dim, 1))
    return CMA(mean=3 * np.ones(dim), sigma=2.0, bounds=bounds, seed=0, cov=_create_cov(dim))


# Based on examples/cma_with_margin_integer.py.
def _create_cmawm_ellipsoid_int() -> CMAwM:
    integer_dim, continuous_dim = 10, 10
    dim = integer_dim + continuous_dim
    bounds = np.concatenate(
        [
            np.tile([-np.inf, np.inf], (continuous_dim, 1)),
            np.tile([-10, 11], (integer_dim, 1)),
        ]
    )
    steps = np.concatenate([np.zeros(continuous_dim), np.ones(integer_dim)])
    return CMAwM(
        mean=5 * np.ones(dim), sigma=2.0, bounds=bounds, steps=steps, seed=0, cov=_create_cov(dim)
    )


# Based on examples/cma_with_margin_binary.py.
def _create_cmawm_ellipsoid_onemax() -> CMAwM:
    binary_dim, continuous_dim = 10, 10
    dim = binary_dim + continuous_dim
    bounds = np.concatenate(
        [
            np.tile([-np.inf, np.inf], (continuous_dim, 1)),
            np.tile([0, 1], (binary_dim, 1)),
        ]
    )
    steps = np.concatenate([np.zeros(continuous_dim), np.ones(binary_dim)])
    return CMAwM(
        mean=np.zeros(dim), sigma=2.0, bounds=bounds, steps=steps, seed=0, cov=_create_cov(dim)
    )


def _get_cma_params(optimizer: CMA) -> tuple[np.ndarray, float, np.ndarray]:
    return optimizer._mean, optimizer._sigma, optimizer._C


def _get_cmawm_params(optimizer: CMAwM) -> tuple[np.ndarray, float, np.ndarray]:
    return _get_cma_params(optimizer._cma)


ALGORITHMS = {
    "CMA": Algorithm(
        scenarios=[
            Scenario("ellipsoid", _create_cma_ellipsoid, ellipsoid),
            Scenario("bounded_ellipsoid", _create_cma_bounded_ellipsoid, ellipsoid),
        ],
        ask_names=["x"],
        get_params=_get_cma_params,
    ),
    "CMAwM": Algorithm(
        scenarios=[
            Scenario("ellipsoid_int", _create_cmawm_ellipsoid_int, ellipsoid),
            Scenario(
                "ellipsoid_onemax",
                _create_cmawm_ellipsoid_onemax,
                lambda x: ellipsoid_onemax(x, 10),
            ),
        ],
        ask_names=["x_for_eval", "x_for_tell"],
        get_params=_get_cmawm_params,
    ),
}
