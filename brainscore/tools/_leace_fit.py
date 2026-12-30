"""The fit of LEACE (least-squares concept erasure) in numpy.

The method is that of Belrose et al. 2023, https://arxiv.org/abs/2306.03819. The steps follow the reference
implementation, https://github.com/EleutherAI/concept-erasure (MIT License).
"""
import numpy as np


def _shrunk(covariance: np.ndarray, n: int) -> np.ndarray:
    """Optimal linear shrinkage toward the identity (Bodnar et al. 2014, https://arxiv.org/abs/1308.2608)."""
    eps = np.finfo(np.float64).eps      # no division by zero for a covariance of zeros
    trace = np.trace(covariance)
    target = np.eye(len(covariance)) * trace / len(covariance)
    # Nothing to shrink; the formula would only add rounding. With one unit the two are equal by construction.
    if np.array_equal(covariance, target):
        return covariance
    target_norm, product = np.sum(target ** 2), np.trace(covariance @ target)
    # Near an isotropic covariance alpha can be below 0, and by rounding above 1. The result can then have
    # negative eigenvalues, and label information stays in the values. The reference implementation has no such limit.
    alpha = 1 - (trace ** 2 * target_norm / n + eps) / (np.sum(covariance ** 2) * target_norm - product ** 2 + eps)
    alpha = np.clip(alpha, 0, 1)
    beta = (1 - alpha) * (product + eps) / (target_norm + eps)
    return alpha * covariance + beta * target


def leace_fit(values: np.ndarray, one_hot: np.ndarray, *, shrinkage: bool,
              svd_tol: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``proj_left``, ``proj_right`` and ``bias`` of the map ``x - proj_left @ proj_right @ (x - bias)``."""
    values, one_hot = np.asarray(values, dtype=np.float64), np.asarray(one_hot, dtype=np.float64)
    n, width = values.shape
    bias = values.mean(axis=0)
    centered = values - bias
    scatter = centered.T @ centered
    scatter = (scatter + scatter.T) / 2
    covariance = _shrunk(scatter / n, n) if shrinkage else scatter / (n - 1)
    cross_covariance = centered.T @ (one_hot - one_hot.mean(axis=0)) / (n - 1)

    # Whiten within the range of the covariance; the limit is that of a pseudo-inverse.
    eigenvalues, vectors = np.linalg.eigh(covariance)
    kept = eigenvalues > eigenvalues[-1] * width * np.finfo(np.float64).eps
    roots = np.sqrt(eigenvalues[kept])
    whiten = vectors[:, kept] / roots @ vectors[:, kept].T
    unwhiten = vectors[:, kept] * roots @ vectors[:, kept].T

    directions, singular_values, _ = np.linalg.svd(whiten @ cross_covariance, full_matrices=False)
    directions = directions * (singular_values > svd_tol)
    # The reference implementation can also limit the trace of the covariance of the result. That step is not needed:
    # the covariance S becomes S - A @ A.T with A = unwhiten @ directions, so its trace never increases.
    return unwhiten @ directions, directions.T @ whiten, bias
