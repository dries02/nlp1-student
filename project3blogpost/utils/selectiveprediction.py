"""This is adapted from my thesis (https://github.com/dries02/cbqa-ood/blob/main/src/eval/utils.py)."""
import numpy as np
import numpy.typing as npt


def risk_coverage_curve(uncertainty: npt.NDArray, correctness: npt.NDArray) -> tuple[npt.NDArray, npt.NDArray]:
    """Compute risk at each coverage level."""
    # Retain the least uncertain predictions first.
    order = np.argsort(uncertainty)
    sorted_uncertainty = uncertainty[order]
    sorted_errors = 1.0 - correctness[order]

    # Every position within a tied group has the same expected error.
    _, starts, counts = np.unique(
        sorted_uncertainty, return_index=True, return_counts=True
    )
    group_error_rates = np.add.reduceat(sorted_errors, starts) / counts
    expected_errors = np.repeat(group_error_rates, counts)

    n = len(uncertainty)
    k = np.arange(1, n + 1, dtype=np.float64)
    coverages = k / n
    risks = np.cumsum(expected_errors) / k
    return coverages, risks


def compute_aurc(uncertainty: npt.NDArray, correctness: npt.NDArray) -> float:
    """Compute the Area Under the Risk-Coverage curve."""
    _, risks = risk_coverage_curve(uncertainty, correctness)
    return float(risks.mean())               # integration over coverage in [0,1]


def compute_e_aurc(uncertainty: npt.NDArray, correctness: npt.NDArray) -> float:
    """Compute the Excess Area Under the Risk-Coverage curve."""
    oracle_uncertainty = 1 - correctness                # correct -> 0, wrong -> 1
    return compute_aurc(uncertainty, correctness) - compute_aurc(oracle_uncertainty, correctness)


def compute_augrc(uncertainty: npt.NDArray, correctness: npt.NDArray) -> float:
    """Compute the Area Under the Generalized Risk Coverage curve."""
    coverages, risks = risk_coverage_curve(uncertainty, correctness)
    return float((coverages * risks).mean())
