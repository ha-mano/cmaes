# Equivalence check

This check compares the optimization trajectories of the base branch and a pull request,
to see whether the pull request changes the behavior of an algorithm.

## Usage

After the existing tests pass on a pull request, add one of the following labels to it.

| Label | Algorithm |
|---|---|
| `equivalence:CMA` | `CMA` |
| `equivalence:CMAwM` | `CMAwM` |

The report is shown on the summary page of the workflow run, and the records are uploaded as an artifact.
To run the check for new commits, remove the label and add it again.

## Report

Each algorithm is run on a few scenarios with a fixed seed.
The following items are compared at every iteration.

* Solutions returned by `ask()`
* Distribution parameters: `mean`, `sigma`, and `cov`

An error is the maximum difference over the population and the dimensions,
in units of the standard deviation of the base distribution.

| Item | Error |
|---|---|
| Solutions, `mean` | `abs(pr - base) / (sigma * sqrt(diag(cov)))` |
| `sigma` | `abs(pr - base) / sigma` |
| `cov` | `abs(pr - base)[i, j] / sqrt(cov[i, i] * cov[j, j])` |

The report shows the first iteration at which each tolerance is violated,
and a chart of the errors for each item.
The job fails if an error exceeds the largest tolerance.

Note that the scenarios differ from the default usage in two points,
because a rounding error would change the solutions completely otherwise.

* The initial covariance matrix has distinct eigenvalues.
* The signs of eigenvectors returned by `np.linalg.eigh` are fixed.

## Running locally

```sh
PYTHONPATH=/path/to/base python3 tools/equivalence/record.py CMA base.npz
PYTHONPATH=. python3 tools/equivalence/record.py CMA pr.npz
python3 tools/equivalence/compare.py base.npz pr.npz --csv errors.csv
```

## Adding an algorithm

Add an entry to `ALGORITHMS` in `algorithms.py`, and create a label `equivalence:<name>`.
