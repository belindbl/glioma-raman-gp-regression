"""Binary Laplace Gaussian Process Classification with biochemical Raman kernels.

Provides:
- Exact Binary Laplace GPC (logistic likelihood, Rasmussen & Williams Alg. 3.1/3.2)
  with MAP-regularized hyperparameter optimization and full latent posterior access.
- Kernel suite: RBF, Matern-5/2, Matern-3/2, RationalQuadratic (isotropic/ARD on PCA),
  plus 2-region and 6-block wavenumber-mapped biochemical additive spectral kernels.
- Exact Gauss-Hermite uncertainty decomposition from q(f* | x*) into marginalized
  probability, total entropy, aleatoric entropy, epistemic mutual information (BALD),
  and latent posterior variance.
- Calibration metrics (NLL, Brier, equal-mass Adaptive ECE) and selective abstention
  (risk-coverage) curves.
- Leakage-free patient-grouped nested CV comparing GPR baselines against GPC models,
  selecting inner-CV candidates by proper log-loss (NLL).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.decomposition import PCA
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    log_loss,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler

from .gpr_followup import _kernel
from .gpr_nested import (
    _fit_spectral_region_gp,
    _patient_stratified_splits,
    _threshold_probability,
)
from .model_config import GPR_CONFIG
from .model_diagnostics import fit_with_convergence_diagnostics
from .spectral_regions import (
    SpectralRegion,
    biochemical_blocks,
    core_biochemical_blocks,
    core_fingerprint_blocks,
    edge_only_blocks,
    two_region_blocks,
    validate_region_partition,
)

# 32-point Gauss-Hermite nodes and normalized weights for exact 1D Gaussian expectations
_GH_NODES, _GH_WEIGHTS = np.polynomial.hermite.hermgauss(32)
_GH_WEIGHTS = _GH_WEIGHTS / np.sqrt(np.pi)


@dataclass(frozen=True)
class LaplaceGPCSettings:
    """Hyperparameter optimization and numerical stability settings for Binary Laplace GPC."""

    jitter: float = 1e-6
    newton_max_iter: int = 50
    newton_tol: float = 1e-7
    amplitude_bounds: tuple[float, float] = (1e-2, 50.0)
    length_scale_bounds: tuple[float, float] = (0.05, 30.0)
    alpha_rq_bounds: tuple[float, float] = (0.1, 50.0)
    # Weak log-normal prior std on log-hyperparameters (0.0 disables MAP penalty)
    log_prior_std: float = 2.0
    n_restarts: int = 2
    optimizer: str = "L-BFGS-B"


GPC_CONFIG = LaplaceGPCSettings()


# ---------------------------------------------------------------------------
# Kernel primitives operating on scaled pairwise distances
# ---------------------------------------------------------------------------

def _eval_stationary_kernel(
    scaled_dist: np.ndarray,
    *,
    family: str,
    length_scale: float,
    alpha_rq: float = 1.0,
) -> np.ndarray:
    """Evaluate a unit-amplitude stationary kernel on non-negative Euclidean distances."""
    r = scaled_dist / max(length_scale, 1e-12)
    if family == "rbf":
        return np.exp(-0.5 * (r ** 2))
    if family == "matern32":
        s = np.sqrt(3.0) * r
        return (1.0 + s) * np.exp(-s)
    if family == "matern52":
        s = np.sqrt(5.0) * r
        return (1.0 + s + (s ** 2) / 3.0) * np.exp(-s)
    if family == "rq":
        return (1.0 + (r ** 2) / (2.0 * max(alpha_rq, 1e-12))) ** (-alpha_rq)
    raise ValueError(f"Unsupported kernel family: {family!r}")


def _pairwise_euclidean(X_a: np.ndarray, X_b: np.ndarray) -> np.ndarray:
    """Numerically stable pairwise Euclidean distance matrix."""
    diff = X_a[:, None, :] - X_b[None, :, :]
    sq = np.maximum(np.sum(diff ** 2, axis=2), 0.0)
    return np.sqrt(sq)


def _ard_distance(X_a: np.ndarray, X_b: np.ndarray, length_scales: np.ndarray) -> np.ndarray:
    """ARD-scaled pairwise Euclidean distance matrix."""
    inv_ls = 1.0 / np.maximum(length_scales, 1e-12)
    Za = X_a * inv_ls[None, :]
    Zb = X_b * inv_ls[None, :]
    return _pairwise_euclidean(Za, Zb)


# ---------------------------------------------------------------------------
# Binary Laplace GPC Core (Rasmussen & Williams Algorithms 3.1 & 3.2)
# ---------------------------------------------------------------------------

def _laplace_mode_logistic(
    K: np.ndarray,
    y: np.ndarray,
    *,
    jitter: float = GPC_CONFIG.jitter,
    max_iter: int = GPC_CONFIG.newton_max_iter,
    tol: float = GPC_CONFIG.newton_tol,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Find posterior mode f_hat for binary logistic GP via damped Newton-Raphson.

    Returns (f_hat, pi_hat, sqrt_W, L_B, log_marginal_likelihood).
    """
    n = len(y)
    K_reg = K + jitter * np.eye(n)
    f = np.zeros(n, dtype=np.float64)

    def _log_lik(f_vec: np.ndarray) -> float:
        return float(np.sum(y * f_vec - np.logaddexp(0.0, f_vec)))

    # Track current objective Psi(f) = log p(y|f) - 0.5 f^T K^{-1} f
    a = np.zeros(n, dtype=np.float64)
    psi_cur = _log_lik(f)

    for _ in range(max_iter):
        pi = expit(f)
        W = np.maximum(pi * (1.0 - pi), 1e-12)
        sqrt_W = np.sqrt(W)
        B = np.eye(n) + (sqrt_W[:, None] * K_reg) * sqrt_W[None, :]
        L_B, _ = cho_factor(B, lower=True, check_finite=False)

        b = W * f + (y - pi)
        Kb = K_reg @ b
        v = solve_triangular(L_B, sqrt_W * Kb, lower=True, check_finite=False)
        u = solve_triangular(L_B.T, v, lower=False, check_finite=False)
        a_new = b - sqrt_W * u
        f_new = K_reg @ a_new

        # Backtracking line search to guarantee monotonic ascent of Psi(f)
        step = 1.0
        psi_new = _log_lik(f_new) - 0.5 * float(f_new @ a_new)
        while psi_new < psi_cur - 1e-10 and step > 1e-4:
            step *= 0.5
            a_try = (1.0 - step) * a + step * a_new
            f_try = (1.0 - step) * f + step * f_new
            psi_try = _log_lik(f_try) - 0.5 * float(f_try @ a_try)
            if psi_try >= psi_cur - 1e-10:
                a_new, f_new, psi_new = a_try, f_try, psi_try
                break

        diff = float(np.max(np.abs(f_new - f)))
        f, a, psi_cur = f_new, a_new, psi_new
        if diff < tol:
            break

    # Final factorization at converged mode
    pi = expit(f)
    W = np.maximum(pi * (1.0 - pi), 1e-12)
    sqrt_W = np.sqrt(W)
    B = np.eye(n) + (sqrt_W[:, None] * K_reg) * sqrt_W[None, :]
    L_B, _ = cho_factor(B, lower=True, check_finite=False)
    log_det_half = float(np.sum(np.log(np.diag(L_B))))
    lml = -0.5 * float(a @ f) + _log_lik(f) - log_det_half
    return f, pi, sqrt_W, L_B, float(lml)


def decompose_binary_latent_uncertainty(
    mu: np.ndarray,
    var: np.ndarray,
) -> dict[str, np.ndarray]:
    """Exact Gauss-Hermite marginalization and aleatoric/epistemic decomposition.

    Given latent Gaussian posterior q(f* | x*) = N(mu, var), computes:
    - probs: E[sigmoid(f*)]
    - total_entropy: H[p(y* | x*, D)]
    - aleatoric_entropy: E[H[p(y* | f*)]]
    - epistemic_mi: BALD mutual information = total_entropy - aleatoric_entropy
    - latent_mean, latent_variance
    """
    mu = np.asarray(mu, dtype=np.float64)
    var = np.maximum(np.asarray(var, dtype=np.float64), 1e-12)
    std = np.sqrt(var)

    # f_grid shape: (N, n_nodes)
    f_grid = mu[:, None] + np.sqrt(2.0) * std[:, None] * _GH_NODES[None, :]
    p_grid = np.clip(expit(f_grid), 1e-12, 1.0 - 1e-12)

    probs = np.clip(p_grid @ _GH_WEIGHTS, 1e-12, 1.0 - 1e-12)
    total_entropy = -(probs * np.log(probs) + (1.0 - probs) * np.log(1.0 - probs))

    node_entropies = -(p_grid * np.log(p_grid) + (1.0 - p_grid) * np.log(1.0 - p_grid))
    aleatoric_entropy = node_entropies @ _GH_WEIGHTS
    epistemic_mi = np.maximum(total_entropy - aleatoric_entropy, 0.0)

    return {
        "probs": probs,
        "total_entropy": total_entropy,
        "aleatoric_entropy": aleatoric_entropy,
        "epistemic_mi": epistemic_mi,
        "latent_mean": mu,
        "latent_variance": var,
    }


def _laplace_predict_latent(
    K_train_test: np.ndarray,
    K_test_diag: np.ndarray,
    y_train: np.ndarray,
    pi_hat: np.ndarray,
    sqrt_W: np.ndarray,
    L_B: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Predict latent mean mu* and variance sigma*^2 (Algorithm 3.2)."""
    mu = K_train_test.T @ (y_train - pi_hat)
    v = solve_triangular(L_B, sqrt_W[:, None] * K_train_test, lower=True, check_finite=False)
    var = np.maximum(K_test_diag - np.sum(v ** 2, axis=0), 1e-10)
    return mu, var


def _log_normal_prior_penalty(theta: np.ndarray, prior_std: float) -> float:
    """Weak zero-mean Gaussian penalty on log-hyperparameters (MAP regularization)."""
    if prior_std <= 0.0:
        return 0.0
    return float(0.5 * np.sum((theta / prior_std) ** 2))


# ---------------------------------------------------------------------------
# Fitters for Feature-Space (PCA) and Additive Spectral-Region Laplace GPC
# ---------------------------------------------------------------------------

def fit_predict_feature_gpc(
    Z_train: np.ndarray,
    y_train: np.ndarray,
    Z_test: np.ndarray,
    *,
    kernel_family: str = "matern52",
    ard: bool = False,
    config: LaplaceGPCSettings = GPC_CONFIG,
    seed: int = 42,
) -> dict:
    """Fit Binary Laplace GPC on feature matrix (e.g., fold-internal PCA) and predict."""
    Z_train = np.asarray(Z_train, dtype=np.float64)
    Z_test = np.asarray(Z_test, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64)
    n_train, n_dim = Z_train.shape

    # Scale distances by training median pairwise distance for isotropic kernels
    if not ard:
        d_tr = _pairwise_euclidean(Z_train, Z_train)
        d_te = _pairwise_euclidean(Z_train, Z_test)
        upper = np.triu_indices(n_train, k=1)
        med = max(float(np.median(d_tr[upper])), 1e-12)
        d_tr_s = d_tr / med
        d_te_s = d_te / med
    else:
        feat_scale = np.maximum(np.std(Z_train, axis=0), 1e-8)
        Z_tr_s = Z_train / feat_scale[None, :]
        Z_te_s = Z_test / feat_scale[None, :]

    is_rq = kernel_family == "rq"
    n_ls = n_dim if ard else 1

    def _build_K(theta: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        amp = float(np.exp(theta[0]))
        ls = np.exp(theta[1 : 1 + n_ls])
        alpha_rq = float(np.exp(theta[1 + n_ls])) if is_rq else 1.0
        if ard:
            dist_tr = _ard_distance(Z_tr_s, Z_tr_s, ls)
            dist_te = _ard_distance(Z_tr_s, Z_te_s, ls)
            K_tr = amp * _eval_stationary_kernel(dist_tr, family=kernel_family, length_scale=1.0, alpha_rq=alpha_rq)
            K_te = amp * _eval_stationary_kernel(dist_te, family=kernel_family, length_scale=1.0, alpha_rq=alpha_rq)
        else:
            K_tr = amp * _eval_stationary_kernel(d_tr_s, family=kernel_family, length_scale=float(ls[0]), alpha_rq=alpha_rq)
            K_te = amp * _eval_stationary_kernel(d_te_s, family=kernel_family, length_scale=float(ls[0]), alpha_rq=alpha_rq)
        K_diag = np.full(len(Z_test), amp, dtype=np.float64)
        return K_tr, K_te, K_diag

    def _objective(theta: np.ndarray) -> float:
        K_tr, _, _ = _build_K(theta)
        try:
            _, _, _, _, lml = _laplace_mode_logistic(
                K_tr, y_train, jitter=config.jitter, max_iter=config.newton_max_iter, tol=config.newton_tol
            )
        except np.linalg.LinAlgError:
            return 1e20
        penalty = _log_normal_prior_penalty(theta, config.log_prior_std)
        return float(-lml + penalty)

    bounds = (
        [tuple(np.log(config.amplitude_bounds))]
        + [tuple(np.log(config.length_scale_bounds))] * n_ls
        + ([tuple(np.log(config.alpha_rq_bounds))] if is_rq else [])
    )

    rng = np.random.default_rng(seed)
    starts = [np.zeros(len(bounds), dtype=np.float64)]
    for _ in range(max(0, config.n_restarts - 1)):
        starts.append(rng.normal(0.0, 0.5, size=len(bounds)))

    best_opt = None
    for x0 in starts:
        x0_clipped = np.array([np.clip(v, lo + 1e-3, hi - 1e-3) for v, (lo, hi) in zip(x0, bounds)])
        opt = minimize(_objective, x0_clipped, method=config.optimizer, bounds=bounds)
        if best_opt is None or opt.fun < best_opt.fun:
            best_opt = opt

    theta_hat = best_opt.x
    K_tr, K_te, K_diag = _build_K(theta_hat)
    _, pi_hat, sqrt_W, L_B, lml = _laplace_mode_logistic(
        K_tr, y_train, jitter=config.jitter, max_iter=config.newton_max_iter, tol=config.newton_tol
    )
    mu, var = _laplace_predict_latent(K_te, K_diag, y_train, pi_hat, sqrt_W, L_B)
    uq = decompose_binary_latent_uncertainty(mu, var)

    params_at_bound = int(
        sum(
            np.isclose(val, b, atol=0.05, rtol=0.0)
            for val, pair in zip(theta_hat, bounds)
            for b in pair
        )
    )
    details = {
        "kernel_family": kernel_family,
        "ard": bool(ard),
        "amplitude": float(np.exp(theta_hat[0])),
        "length_scales": np.exp(theta_hat[1 : 1 + n_ls]).tolist(),
        "log_marginal_likelihood": float(lml),
        "optimizer_success": bool(best_opt.success),
        "parameters_at_bound": params_at_bound,
    }
    return {**uq, "details": details}


def fit_predict_additive_region_gpc(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    regions: tuple[SpectralRegion, ...],
    *,
    kernel_family: str = "matern52",
    config: LaplaceGPCSettings = GPC_CONFIG,
    seed: int = 42,
) -> dict:
    """Fit Binary Laplace GPC with an additive kernel across contiguous Raman spectral blocks.

    K(x, x') = sum_b sigma_b^2 * k_family(d_b(x^(b), x'^(b)) / (med_b * l_b))
    where med_b is the training-fold median pairwise Euclidean distance in block b.
    """
    X_train = np.asarray(X_train, dtype=np.float64)
    X_test = np.asarray(X_test, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64)
    validate_region_partition(regions, n_channels=X_train.shape[1], require_full_coverage=False)

    n_train = len(X_train)
    n_blocks = len(regions)
    upper = np.triu_indices(n_train, k=1)

    scaled_tr: list[np.ndarray] = []
    scaled_te: list[np.ndarray] = []
    for reg in regions:
        d_tr = _pairwise_euclidean(X_train[:, reg.indices], X_train[:, reg.indices])
        d_te = _pairwise_euclidean(X_train[:, reg.indices], X_test[:, reg.indices])
        med = max(float(np.median(d_tr[upper])), 1e-12)
        scaled_tr.append(d_tr / med)
        scaled_te.append(d_te / med)

    def _build_K(theta: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        amps = np.exp(theta[:n_blocks])
        lengths = np.exp(theta[n_blocks : 2 * n_blocks])
        K_tr = np.zeros((n_train, n_train), dtype=np.float64)
        K_te = np.zeros((n_train, len(X_test)), dtype=np.float64)
        for idx in range(n_blocks):
            K_tr += amps[idx] * _eval_stationary_kernel(
                scaled_tr[idx], family=kernel_family, length_scale=float(lengths[idx])
            )
            K_te += amps[idx] * _eval_stationary_kernel(
                scaled_te[idx], family=kernel_family, length_scale=float(lengths[idx])
            )
        K_diag = np.full(len(X_test), float(np.sum(amps)), dtype=np.float64)
        return K_tr, K_te, K_diag

    def _objective(theta: np.ndarray) -> float:
        K_tr, _, _ = _build_K(theta)
        try:
            _, _, _, _, lml = _laplace_mode_logistic(
                K_tr, y_train, jitter=config.jitter, max_iter=config.newton_max_iter, tol=config.newton_tol
            )
        except np.linalg.LinAlgError:
            return 1e20
        penalty = _log_normal_prior_penalty(theta, config.log_prior_std)
        return float(-lml + penalty)

    bounds = (
        [tuple(np.log(config.amplitude_bounds))] * n_blocks
        + [tuple(np.log(config.length_scale_bounds))] * n_blocks
    )
    init_amp = np.log(1.0 / n_blocks)
    base_start = np.array([init_amp] * n_blocks + [0.0] * n_blocks, dtype=np.float64)

    rng = np.random.default_rng(seed)
    starts = [base_start]
    for _ in range(max(0, config.n_restarts - 1)):
        starts.append(base_start + rng.normal(0.0, 0.4, size=len(bounds)))

    best_opt = None
    for x0 in starts:
        x0_clipped = np.array([np.clip(v, lo + 1e-3, hi - 1e-3) for v, (lo, hi) in zip(x0, bounds)])
        opt = minimize(_objective, x0_clipped, method=config.optimizer, bounds=bounds)
        if best_opt is None or opt.fun < best_opt.fun:
            best_opt = opt

    theta_hat = best_opt.x
    K_tr, K_te, K_diag = _build_K(theta_hat)
    _, pi_hat, sqrt_W, L_B, lml = _laplace_mode_logistic(
        K_tr, y_train, jitter=config.jitter, max_iter=config.newton_max_iter, tol=config.newton_tol
    )
    mu, var = _laplace_predict_latent(K_te, K_diag, y_train, pi_hat, sqrt_W, L_B)
    uq = decompose_binary_latent_uncertainty(mu, var)

    amps = np.exp(theta_hat[:n_blocks])
    lengths = np.exp(theta_hat[n_blocks : 2 * n_blocks])
    amp_sum = float(np.sum(amps)) or 1.0
    block_weights = {
        reg.name: {
            "label": reg.label,
            "wn_start": reg.wn_start,
            "wn_end": reg.wn_end,
            "n_channels": reg.n_channels,
            "amplitude": float(amps[i]),
            "amplitude_fraction": float(amps[i] / amp_sum),
            "length_scale": float(lengths[i]),
        }
        for i, reg in enumerate(regions)
    }
    params_at_bound = int(
        sum(
            np.isclose(val, b, atol=0.05, rtol=0.0)
            for val, pair in zip(theta_hat, bounds)
            for b in pair
        )
    )
    details = {
        "kernel_family": kernel_family,
        "n_blocks": n_blocks,
        "log_marginal_likelihood": float(lml),
        "optimizer_success": bool(best_opt.success),
        "parameters_at_bound": params_at_bound,
        "block_weights": block_weights,
    }
    return {**uq, "details": details}


# ---------------------------------------------------------------------------
# Calibration & Selective Abstention (Risk-Coverage) Metrics
# ---------------------------------------------------------------------------

def adaptive_ece_binary(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 5) -> float:
    """Equal-mass quantile Adaptive ECE for binary probabilities (suitable for small N)."""
    y_true = np.asarray(y_true, dtype=np.float64)
    probs = np.clip(np.asarray(probs, dtype=np.float64), 1e-12, 1.0 - 1e-12)
    order = np.argsort(probs)
    bins = np.array_split(order, min(n_bins, len(y_true)))
    n = len(y_true)
    return float(
        sum((len(b) / n) * abs(float(y_true[b].mean()) - float(probs[b].mean())) for b in bins if len(b) > 0)
    )


def risk_coverage_summary(
    y_true: np.ndarray,
    probs: np.ndarray,
    uncertainty: np.ndarray,
    coverages: Sequence[float] = (1.0, 0.9, 0.8, 0.7),
) -> dict[str, float]:
    """Compute accuracy, balanced accuracy, and error rate when abstaining on highest-uncertainty cases."""
    y_true = np.asarray(y_true, dtype=int)
    probs = np.asarray(probs, dtype=np.float64)
    uncertainty = np.asarray(uncertainty, dtype=np.float64)
    preds = (probs >= 0.5).astype(int)

    order = np.argsort(uncertainty)  # ascending: most certain first
    n = len(y_true)
    out: dict[str, float] = {}
    for cov in coverages:
        k = max(2, int(round(cov * n)))
        keep = order[:k]
        pct = int(round(cov * 100))
        out[f"acc_at_{pct}pct"] = float(accuracy_score(y_true[keep], preds[keep]))
        out[f"err_at_{pct}pct"] = float(1.0 - out[f"acc_at_{pct}pct"])
        if len(np.unique(y_true[keep])) == 2:
            out[f"bal_acc_at_{pct}pct"] = float(balanced_accuracy_score(y_true[keep], preds[keep]))
        else:
            out[f"bal_acc_at_{pct}pct"] = out[f"acc_at_{pct}pct"]
    return out


def evaluate_binary_predictions(
    y_true: np.ndarray,
    probs: np.ndarray,
    *,
    total_entropy: np.ndarray | None = None,
    aleatoric_entropy: np.ndarray | None = None,
    epistemic_mi: np.ndarray | None = None,
    n_ece_bins: int = 5,
) -> dict[str, float]:
    """Compute discrimination, proper scoring rules, Adaptive ECE, and selective abstention metrics."""
    y_true = np.asarray(y_true, dtype=int)
    probs = np.clip(np.asarray(probs, dtype=np.float64), 1e-12, 1.0 - 1e-12)
    preds = (probs >= 0.5).astype(int)

    metrics: dict[str, float] = {
        "roc_auc": float(roc_auc_score(y_true, probs)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, preds)),
        "accuracy": float(accuracy_score(y_true, preds)),
        "log_loss": float(log_loss(y_true, probs, labels=[0, 1])),
        "brier": float(np.mean((probs - y_true) ** 2)),
        "adaptive_ece": adaptive_ece_binary(y_true, probs, n_bins=n_ece_bins),
    }

    if total_entropy is None:
        total_entropy = -(probs * np.log(probs) + (1.0 - probs) * np.log(1.0 - probs))
    metrics["mean_total_entropy"] = float(np.mean(total_entropy))

    if aleatoric_entropy is not None:
        metrics["mean_aleatoric_entropy"] = float(np.mean(aleatoric_entropy))
    if epistemic_mi is not None:
        metrics["mean_epistemic_mi"] = float(np.mean(epistemic_mi))

    # Risk-coverage ranked by total entropy (available for all models, GPR & GPC)
    rc_tot = risk_coverage_summary(y_true, probs, total_entropy)
    metrics["acc_at_80pct_cov_total_ent"] = rc_tot["acc_at_80pct"]
    metrics["bal_acc_at_80pct_cov_total_ent"] = rc_tot["bal_acc_at_80pct"]

    if epistemic_mi is not None and np.ptp(epistemic_mi) > 1e-12:
        rc_epi = risk_coverage_summary(y_true, probs, epistemic_mi)
        metrics["acc_at_80pct_cov_epistemic"] = rc_epi["acc_at_80pct"]
        metrics["bal_acc_at_80pct_cov_epistemic"] = rc_epi["bal_acc_at_80pct"]
    else:
        metrics["acc_at_80pct_cov_epistemic"] = float("nan")
        metrics["bal_acc_at_80pct_cov_epistemic"] = float("nan")

    return metrics


# ---------------------------------------------------------------------------
# Head-to-Head Model Registry & Nested Patient-Grouped CV Benchmark
# ---------------------------------------------------------------------------

GPC_BENCHMARK_MODELS: tuple[dict, ...] = (
    # Existing GPR baselines (threshold probability)
    {
        "model_id": "gpr_pca8_ard_rbf",
        "label": "GPR Baseline: PCA-8 ARD RBF",
        "kind": "gpr_pca",
        "n_components": 8,
        "ard": True,
    },
    {
        "model_id": "gpr_two_region_rbf",
        "label": "GPR Baseline: 2-Region Additive RBF",
        "kind": "gpr_two_region",
    },
    # Feature-space Laplace GPC (PCA-8) across kernel families
    {
        "model_id": "gpc_pca8_iso_rbf",
        "label": "GPC: PCA-8 Isotropic RBF",
        "kind": "gpc_pca",
        "n_components": 8,
        "kernel_family": "rbf",
        "ard": False,
    },
    {
        "model_id": "gpc_pca8_iso_matern52",
        "label": "GPC: PCA-8 Isotropic Matern-5/2",
        "kind": "gpc_pca",
        "n_components": 8,
        "kernel_family": "matern52",
        "ard": False,
    },
    {
        "model_id": "gpc_pca8_iso_matern32",
        "label": "GPC: PCA-8 Isotropic Matern-3/2",
        "kind": "gpc_pca",
        "n_components": 8,
        "kernel_family": "matern32",
        "ard": False,
    },
    {
        "model_id": "gpc_pca8_iso_rq",
        "label": "GPC: PCA-8 RationalQuadratic",
        "kind": "gpc_pca",
        "n_components": 8,
        "kernel_family": "rq",
        "ard": False,
    },
    {
        "model_id": "gpc_pca8_ard_matern52",
        "label": "GPC: PCA-8 ARD Matern-5/2",
        "kind": "gpc_pca",
        "n_components": 8,
        "kernel_family": "matern52",
        "ard": True,
    },
    # Full 1,167-channel additive region Laplace GPC
    {
        "model_id": "gpc_two_region_rbf",
        "label": "GPC: 2-Region Additive RBF",
        "kind": "gpc_two_region",
        "kernel_family": "rbf",
    },
    {
        "model_id": "gpc_two_region_matern52",
        "label": "GPC: 2-Region Additive Matern-5/2",
        "kind": "gpc_two_region",
        "kernel_family": "matern52",
    },
    {
        "model_id": "gpc_biochem6_rbf",
        "label": "GPC: 6-Block Biochemical Additive RBF",
        "kind": "gpc_biochem6",
        "kernel_family": "rbf",
    },
    {
        "model_id": "gpc_biochem6_matern52",
        "label": "GPC: 6-Block Biochemical Additive Matern-5/2",
        "kind": "gpc_biochem6",
        "kernel_family": "matern52",
    },
)

EDGE_VS_CORE_ABLATION_MODELS: tuple[dict, ...] = (
    {
        "model_id": "gpc_biochem6_rbf",
        "label": "Full 6-Block (250-1800 & 2700-3400 cm^-1) RBF",
        "kind": "gpc_biochem6",
        "kernel_family": "rbf",
    },
    {
        "model_id": "gpc_biochem6_matern52",
        "label": "Full 6-Block (250-1800 & 2700-3400 cm^-1) Matern-5/2",
        "kind": "gpc_biochem6",
        "kernel_family": "matern52",
    },
    {
        "model_id": "gpc_core4_rbf",
        "label": "Core 4-Block (600-1800 & 2700-3080 cm^-1) RBF",
        "kind": "gpc_core4",
        "kernel_family": "rbf",
    },
    {
        "model_id": "gpc_core4_matern52",
        "label": "Core 4-Block (600-1800 & 2700-3080 cm^-1) Matern-5/2",
        "kind": "gpc_core4",
        "kernel_family": "matern52",
    },
    {
        "model_id": "gpc_core_fp3_matern52",
        "label": "Core Fingerprint 3-Block (600-1800 cm^-1) Matern-5/2",
        "kind": "gpc_core_fp3",
        "kernel_family": "matern52",
    },
    {
        "model_id": "gpc_edge2_rbf",
        "label": "Edge-Only 2-Block (<600 & >3080 cm^-1) RBF",
        "kind": "gpc_edge2",
        "kernel_family": "rbf",
    },
    {
        "model_id": "gpc_edge2_matern52",
        "label": "Edge-Only 2-Block (<600 & >3080 cm^-1) Matern-5/2",
        "kind": "gpc_edge2",
        "kernel_family": "matern52",
    },
)


def fit_predict_benchmark_model(
    X: np.ndarray,
    y: np.ndarray,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    spec: dict,
    *,
    seed: int = 42,
    config: LaplaceGPCSettings = GPC_CONFIG,
) -> dict:
    """Fit one benchmark model strictly on training patients and predict held-out patients."""
    X_tr, X_te = X[train_idx], X[test_idx]
    y_tr = y[train_idx]
    kind = spec["kind"]

    if kind == "gpr_pca":
        n_comp = min(int(spec["n_components"]), X_tr.shape[0] - 1, X_tr.shape[1])
        pca = PCA(n_components=n_comp, svd_solver="full").fit(X_tr)
        Z_tr, Z_te = pca.transform(X_tr), pca.transform(X_te)
        gp = GaussianProcessRegressor(
            kernel=_kernel(n_comp, ard=bool(spec["ard"])),
            alpha=GPR_CONFIG.alpha_jitter,
            normalize_y=GPR_CONFIG.normalize_y,
            n_restarts_optimizer=GPR_CONFIG.n_restarts_optimizer,
            random_state=int(seed),
        )
        gp, diag = fit_with_convergence_diagnostics(gp, Z_tr, y_tr)
        mean, scale = gp.predict(Z_te, return_std=True)
        probs = _threshold_probability(mean, scale, "normal")
        p_clip = np.clip(probs, 1e-12, 1.0 - 1e-12)
        tot_ent = -(p_clip * np.log(p_clip) + (1.0 - p_clip) * np.log(1.0 - p_clip))
        return {
            "probs": probs,
            "total_entropy": tot_ent,
            "aleatoric_entropy": None,
            "epistemic_mi": None,
            "latent_variance": scale ** 2,
            "details": diag,
        }

    if kind == "gpr_two_region":
        mean, scale, details = _fit_spectral_region_gp(X_tr, y_tr, X_te, (1, 2))
        probs = _threshold_probability(mean, scale, "normal")
        p_clip = np.clip(probs, 1e-12, 1.0 - 1e-12)
        tot_ent = -(p_clip * np.log(p_clip) + (1.0 - p_clip) * np.log(1.0 - p_clip))
        return {
            "probs": probs,
            "total_entropy": tot_ent,
            "aleatoric_entropy": None,
            "epistemic_mi": None,
            "latent_variance": scale ** 2,
            "details": details,
        }

    if kind == "gpc_pca":
        n_comp = min(int(spec["n_components"]), X_tr.shape[0] - 1, X_tr.shape[1])
        pca = PCA(n_components=n_comp, svd_solver="full").fit(X_tr)
        scaler = StandardScaler().fit(pca.transform(X_tr))
        Z_tr = scaler.transform(pca.transform(X_tr))
        Z_te = scaler.transform(pca.transform(X_te))
        return fit_predict_feature_gpc(
            Z_tr,
            y_tr,
            Z_te,
            kernel_family=spec["kernel_family"],
            ard=bool(spec["ard"]),
            config=config,
            seed=seed,
        )

    if kind == "gpc_two_region":
        return fit_predict_additive_region_gpc(
            X_tr,
            y_tr,
            X_te,
            two_region_blocks(),
            kernel_family=spec["kernel_family"],
            config=config,
            seed=seed,
        )

    if kind == "gpc_biochem6":
        return fit_predict_additive_region_gpc(
            X_tr,
            y_tr,
            X_te,
            biochemical_blocks(),
            kernel_family=spec["kernel_family"],
            config=config,
            seed=seed,
        )

    if kind == "gpc_core4":
        return fit_predict_additive_region_gpc(
            X_tr,
            y_tr,
            X_te,
            core_biochemical_blocks(),
            kernel_family=spec["kernel_family"],
            config=config,
            seed=seed,
        )

    if kind == "gpc_core_fp3":
        return fit_predict_additive_region_gpc(
            X_tr,
            y_tr,
            X_te,
            core_fingerprint_blocks(),
            kernel_family=spec["kernel_family"],
            config=config,
            seed=seed,
        )

    if kind == "gpc_edge2":
        return fit_predict_additive_region_gpc(
            X_tr,
            y_tr,
            X_te,
            edge_only_blocks(),
            kernel_family=spec["kernel_family"],
            config=config,
            seed=seed,
        )

    raise ValueError(f"Unknown benchmark model kind: {kind!r}")


def run_gpc_nested_benchmark(
    patient_ids: np.ndarray,
    X: np.ndarray,
    y: np.ndarray,
    *,
    models: Sequence[dict] = GPC_BENCHMARK_MODELS,
    seeds: Sequence[int] = (42, 101, 202),
    n_outer_splits: int = 4,
    n_inner_splits: int = 3,
    include_nested_selector: bool = True,
    config: LaplaceGPCSettings = GPC_CONFIG,
) -> dict[str, pd.DataFrame]:
    """Run patient-grouped CV for all candidate models plus NLL-selected nested GPC.

    Returns dict with DataFrames:
    - `summary`: Mean +/- std metrics across seeds per model (plus nested NLL selector)
    - `metrics_by_seed`: Per-seed OOF metrics
    - `predictions`: Patient-level OOF probabilities and UQ components
    - `biochem_weights`: Learned per-block amplitudes and lengthscales for 6-block models
    - `nested_selections`: Which GPC candidate won inner-CV log-loss on each outer fold
    """
    patient_ids = np.asarray(patient_ids)
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=int)
    if len(np.unique(patient_ids)) != len(patient_ids):
        raise ValueError("Benchmark requires exactly one row per unique patient.")

    n_patients = len(patient_ids)
    metric_rows: list[dict] = []
    pred_rows: list[dict] = []
    weight_rows: list[dict] = []
    selection_rows: list[dict] = []

    gpc_candidates = [m for m in models if m["kind"].startswith("gpc_")]

    for seed in seeds:
        outer_splits = list(_patient_stratified_splits(patient_ids, y, n_splits=n_outer_splits, seed=seed))

        # 1. Evaluate each fixed model across outer folds
        for spec in models:
            oof_probs = np.zeros(n_patients, dtype=np.float64)
            oof_tot = np.zeros(n_patients, dtype=np.float64)
            oof_alea = np.full(n_patients, np.nan, dtype=np.float64)
            oof_epi = np.full(n_patients, np.nan, dtype=np.float64)
            oof_var = np.zeros(n_patients, dtype=np.float64)
            bound_hits = 0

            for fold_idx, (tr_idx, te_idx) in enumerate(outer_splits):
                out = fit_predict_benchmark_model(
                    X, y, tr_idx, te_idx, spec, seed=int(seed) + fold_idx * 17, config=config
                )
                oof_probs[te_idx] = out["probs"]
                oof_tot[te_idx] = out["total_entropy"]
                oof_var[te_idx] = out["latent_variance"]
                if out["aleatoric_entropy"] is not None:
                    oof_alea[te_idx] = out["aleatoric_entropy"]
                if out["epistemic_mi"] is not None:
                    oof_epi[te_idx] = out["epistemic_mi"]

                details = out.get("details", {})
                bound_hits += int(details.get("parameters_at_bound", 0))
                if "block_weights" in details:
                    for block_name, binfo in details["block_weights"].items():
                        weight_rows.append({
                            "model_id": spec["model_id"],
                            "seed": int(seed),
                            "outer_fold": fold_idx,
                            "block": block_name,
                            "label": binfo["label"],
                            "wn_start": binfo["wn_start"],
                            "wn_end": binfo["wn_end"],
                            "amplitude": binfo["amplitude"],
                            "amplitude_fraction": binfo["amplitude_fraction"],
                            "length_scale": binfo["length_scale"],
                        })

            has_decomp = np.isfinite(oof_epi).all()
            m = evaluate_binary_predictions(
                y,
                oof_probs,
                total_entropy=oof_tot,
                aleatoric_entropy=oof_alea if has_decomp else None,
                epistemic_mi=oof_epi if has_decomp else None,
            )
            metric_rows.append({
                "model_id": spec["model_id"],
                "label": spec["label"],
                "seed": int(seed),
                "total_bound_hits": bound_hits,
                **m,
            })
            for i in range(n_patients):
                pred_rows.append({
                    "model_id": spec["model_id"],
                    "seed": int(seed),
                    "patient_id": patient_ids[i],
                    "y_true": int(y[i]),
                    "prob": float(oof_probs[i]),
                    "total_entropy": float(oof_tot[i]),
                    "aleatoric_entropy": float(oof_alea[i]),
                    "epistemic_mi": float(oof_epi[i]),
                    "latent_variance": float(oof_var[i]),
                })

        # 2. Optional nested NLL-selected GPC
        if include_nested_selector and gpc_candidates:
            oof_probs = np.zeros(n_patients, dtype=np.float64)
            oof_tot = np.zeros(n_patients, dtype=np.float64)
            oof_alea = np.zeros(n_patients, dtype=np.float64)
            oof_epi = np.zeros(n_patients, dtype=np.float64)
            oof_var = np.zeros(n_patients, dtype=np.float64)

            for fold_idx, (tr_idx, te_idx) in enumerate(outer_splits):
                inner_splits = list(
                    _patient_stratified_splits(
                        patient_ids[tr_idx], y[tr_idx], n_splits=n_inner_splits, seed=int(seed) * 31 + fold_idx
                    )
                )
                best_spec = None
                best_inner_nll = float("inf")
                for cand in gpc_candidates:
                    inner_probs = np.zeros(len(tr_idx), dtype=np.float64)
                    for in_fold, (in_tr, in_va) in enumerate(inner_splits):
                        in_out = fit_predict_benchmark_model(
                            X,
                            y,
                            tr_idx[in_tr],
                            tr_idx[in_va],
                            cand,
                            seed=int(seed) + fold_idx * 17 + in_fold,
                            config=config,
                        )
                        inner_probs[in_va] = in_out["probs"]
                    cand_nll = float(log_loss(y[tr_idx], np.clip(inner_probs, 1e-12, 1.0 - 1e-12), labels=[0, 1]))
                    if cand_nll < best_inner_nll:
                        best_inner_nll = cand_nll
                        best_spec = cand

                selection_rows.append({
                    "seed": int(seed),
                    "outer_fold": fold_idx,
                    "selected_model_id": best_spec["model_id"],
                    "inner_log_loss": best_inner_nll,
                })
                out = fit_predict_benchmark_model(
                    X, y, tr_idx, te_idx, best_spec, seed=int(seed) + fold_idx * 17, config=config
                )
                oof_probs[te_idx] = out["probs"]
                oof_tot[te_idx] = out["total_entropy"]
                oof_alea[te_idx] = out["aleatoric_entropy"]
                oof_epi[te_idx] = out["epistemic_mi"]
                oof_var[te_idx] = out["latent_variance"]

            m = evaluate_binary_predictions(
                y,
                oof_probs,
                total_entropy=oof_tot,
                aleatoric_entropy=oof_alea,
                epistemic_mi=oof_epi,
            )
            metric_rows.append({
                "model_id": "nested_gpc_nll_selected",
                "label": "Nested GPC (Inner-CV NLL Selected)",
                "seed": int(seed),
                "total_bound_hits": 0,
                **m,
            })

    metrics_df = pd.DataFrame(metric_rows)
    numeric_cols = [c for c in metrics_df.columns if c not in ("model_id", "label", "seed")]
    summary_rows = []
    for (model_id, label), grp in metrics_df.groupby(["model_id", "label"], sort=False):
        row = {"model_id": model_id, "label": label, "n_seeds": len(grp)}
        for col in numeric_cols:
            vals = grp[col].dropna()
            row[f"{col}_mean"] = float(vals.mean()) if len(vals) else float("nan")
            row[f"{col}_std"] = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
        summary_rows.append(row)

    return {
        "summary": pd.DataFrame(summary_rows),
        "metrics_by_seed": metrics_df,
        "predictions": pd.DataFrame(pred_rows),
        "biochem_weights": pd.DataFrame(weight_rows),
        "nested_selections": pd.DataFrame(selection_rows),
    }
