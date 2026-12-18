"""
Usage:
  PYTHONPATH=REPOSITORY record.py ALGORITHM OUTPUT

Run the scenarios of an algorithm with the cmaes package found in PYTHONPATH,
and save the solutions and the distribution parameters of every iteration.

Example:
  PYTHONPATH=. python3 tools/equivalence/record.py CMAwM pr.npz
"""

from __future__ import annotations

import argparse

import cmaes
import numpy as np

from algorithms import ALGORITHMS
from algorithms import Algorithm
from algorithms import Scenario

N_ITERATIONS = 200

parser = argparse.ArgumentParser()
parser.add_argument("algorithm", choices=list(ALGORITHMS))
parser.add_argument("output")
args = parser.parse_args()


# The sign of an eigenvector is arbitrary, and a rounding error may flip it.
# Since solutions are sampled along the eigenvectors, such a flip would change
# the solutions completely even though the distribution is the same.
def fix_eigenvector_signs() -> None:
    """Make the signs of eigenvectors returned by np.linalg.eigh deterministic"""
    eigh = np.linalg.eigh

    def eigh_with_fixed_signs(a: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        w, v = eigh(a)
        # Make the component with the largest absolute value positive.
        i = np.argmax(np.abs(v), axis=0)
        return w, v * np.sign(v[i, np.arange(v.shape[1])])

    np.linalg.eigh = eigh_with_fixed_signs


def record(algorithm: Algorithm, scenario: Scenario) -> dict[str, np.ndarray]:
    optimizer = scenario.create_optimizer()
    records: dict[str, list] = {name: [] for name in algorithm.ask_names}
    records.update({"mean": [], "sigma": [], "cov": []})

    def record_params() -> None:
        mean, sigma, cov = algorithm.get_params(optimizer)
        records["mean"].append(np.copy(mean))
        records["sigma"].append(sigma)
        records["cov"].append(np.copy(cov))

    record_params()
    for _ in range(N_ITERATIONS):
        solutions = []
        population = []
        for _ in range(optimizer.population_size):
            xs = optimizer.ask()
            if not isinstance(xs, tuple):
                xs = (xs,)
            value = scenario.objective(xs[0])
            solutions.append((xs[-1], value))
            population.append(xs)
        optimizer.tell(solutions)

        for i, name in enumerate(algorithm.ask_names):
            records[name].append(np.array([xs[i] for xs in population]))
        record_params()

    return {f"{scenario.name}/{name}": np.array(values) for name, values in records.items()}


def main() -> None:
    print(f"cmaes: {cmaes.__file__}")
    fix_eigenvector_signs()
    algorithm = ALGORITHMS[args.algorithm]
    records = {"algorithm": np.array(args.algorithm)}
    for scenario in algorithm.scenarios:
        records.update(record(algorithm, scenario))
    np.savez_compressed(args.output, **records)


if __name__ == "__main__":
    main()
