"""Unified 10-approach GPR evaluation suite (Track A: APOLLO + Track B: Raw).

Implements all 10 GPR approaches under strictly leakage-free patient-stratified CV:
Track A (from APOLLO `data/preprocessed.npy`):
  A1: Region-aware SavGol 1st deriv + patient L2 re-norm + fold-internal PCA + Matern-5/2 GPR
  A2: Per-region L2 re-norm + 4-block biochemical additive Matern-5/2 GPR (no global PCA)
  A3: Entry-bag fold-internal PCA + Mean-embedding Matern-5/2 set-kernel GPR
  A4: APOLLO patient mean + spherical dispersion (1 - ||mean||_2^2) -> Heteroscedastic Matern-5/2 GPR
  A5: APOLLO 2-region additive Matern-5/2 -> Dirichlet-Based Exact GPR (Milios et al., 2018)

Track B (from `data/raw_merged.npy`):
  R1: Despiked + gentle 2nd-order IModPoly (no zero-clip) + per-region L2 + fold PCA -> Matern-5/2 GPR
  R2: Baseline-free raw SavGol 1st deriv + per-region L2 -> 4-block biochemical additive Matern-5/2 GPR
  R3: Strictly fold-internal EMSC (baseline + scaling) + fold PCA -> Heteroscedastic Matern-5/2 GPR
  R4: Silent-region SNR-weighted aggregation -> 2-region additive Heteroscedastic Matern-5/2 GPR (1/SNR^2)
  R5: Two-Stage Bayesian GPR (1D GP spectral decomp -> Stage-2 Dirichlet/Heteroscedastic 2-region GPR)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import norm
from sklearn.decomposition import PCA
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    log_loss,
    mean_absolute_error,
    mean_squared_error,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold

from .raw_gpr_approaches import FP_WIDTH, per_region_l2_normalize
from .spectral_regions import (
    SpectralRegion,
    apollo_processed_wavenumbers,
    core_biochemical_blocks,
    two_region_blocks,
)

# 32-point Gauss-Hermite nodes and weights for exact 1D Gaussian expectations
_GH_NODES, _GH_WEIGHTS = np.polynomial.hermite.hermgauss(32)
_GH_WEIGHTS = _GH_WEIGHTS / np.sqrt(np.pi)


@dataclass(frozen=True)
class GPRSettings:
    """MAP-regularized hyperparameter bounds for numerically stable GPR on small N."""

    jitter: float = 1e-6
    amplitude_bounds: tuple[float, float] = (0.05, 25.0)
    length_scale_bounds: tuple[float, float] = (0.15, 20.0)
    noise_bounds: tuple[float, float] = (0.02, 2.5)
    gamma_bounds: tuple[float, float] = (1e-4, 2.5)
    log_prior_std: float = 2.0
    optimizer: str = "L-BFGS-B"


SETTINGS = GPRSettings()


# ---------------------------------------------------------------------------
# Distance & kernel primitives
# ---------------------------------------------------------------------------

def _pairwise_euclidean(X_a: np.ndarray, X_b: np.ndarray) -> np.ndarray:
    diff = X_a[:, None, :] - X_b[None, :, :]
    return np.sqrt(np.maximum(np.sum(diff ** 2, axis=2), 0.0))


def _matern52(scaled_dist: np.ndarray, length_scale: float) -> np.ndarray:
    r = scaled_dist / max(length_scale, 1e-12)
    s = np.sqrt(5.0) * r
    return (1.0 + s + (s ** 2) / 3.0) * np.exp(-s)


def _median_scale_distances(
    D_train: np.ndarray,
    D_cross: np.ndarray,
    D_test_self: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, float]:
    """Scale pairwise distances by training-set median pairwise distance."""
    iu = np.triu_indices(D_train.shape[0], k=1)
    med = float(np.median(D_train[iu])) if len(iu[0]) else 1.0
    scale = max(med, 1e-12)
    D_tr_s = D_train / scale
    D_cr_s = D_cross / scale
    D_te_s = None if D_test_self is None else (D_test_self / scale)
    return D_tr_s, D_cr_s, D_te_s, scale


def _block_distance_matrices(
    X_train: np.ndarray,
    X_val: np.ndarray,
    regions: Sequence[SpectralRegion],
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Compute median-scaled pairwise Euclidean distance matrices for each spectral block."""
    tr_blocks, cr_blocks = [], []
    for reg in regions:
        Xa = X_train[:, reg.indices]
        Xb = X_val[:, reg.indices]
        d_tr = _pairwise_euclidean(Xa, Xa)
        d_cr = _pairwise_euclidean(Xa, Xb)
        d_tr_s, d_cr_s, _, _ = _median_scale_distances(d_tr, d_cr)
        tr_blocks.append(d_tr_s)
        cr_blocks.append(d_cr_s)
    return tr_blocks, cr_blocks


# ---------------------------------------------------------------------------
# Fold-internal EMSC (Approach R3)
# ---------------------------------------------------------------------------

def fit_apply_emsc_fold(
    X_train_raw_active: np.ndarray,
    X_val_raw_active: np.ndarray,
    *,
    poly_degree: int = 3,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Strictly fold-internal Extended Multiplicative Signal Correction (EMSC).

    Fits reference mean spectrum strictly on training patients, independently per
    retained region (Fingerprint [:803] and High-Wavenumber [803:]), correcting
    additive polynomial fluorescence and multiplicative scaling.

    Returns (X_tr_emsc_l2, X_va_emsc_l2, v_tr_resid, v_va_resid).
    """
    wn = apollo_processed_wavenumbers()

    def _emsc_region(X_tr_reg: np.ndarray, X_va_reg: np.ndarray, wn_reg: np.ndarray):
        ref = X_tr_reg.mean(axis=0)
        ref = ref / max(float(np.linalg.norm(ref)), 1e-12)
        t = np.linspace(-1.0, 1.0, len(wn_reg), dtype=np.float64)
        # Design matrix: [ref, 1, t, t^2, ..., t^d]
        cols = [ref] + [t ** deg for deg in range(poly_degree + 1)]
        M = np.column_stack(cols)  # (C, d+2)

        def _transform(X_reg: np.ndarray):
            # Solve M @ coef = y for each row y
            coef, _, _, _ = np.linalg.lstsq(M, X_reg.T, rcond=None)  # (d+2, N)
            b = coef[0]  # multiplicative scaling
            poly_part = M[:, 1:] @ coef[1:]  # (C, N)
            resid = X_reg.T - (M @ coef)  # (C, N)
            # Guard against tiny/negative b
            b_safe = np.where(np.abs(b) > 1e-4, b, np.sign(b + 1e-12) * 1e-4)
            corrected = (X_reg.T - poly_part) / b_safe[None, :]
            resid_energy = np.mean((resid / b_safe[None, :]) ** 2, axis=0)
            return corrected.T, resid_energy

        tr_corr, tr_res = _transform(X_tr_reg)
        va_corr, va_res = _transform(X_va_reg)
        return tr_corr, va_corr, tr_res, va_res

    fp_tr, fp_va, fp_res_tr, fp_res_va = _emsc_region(
        X_train_raw_active[:, :FP_WIDTH], X_val_raw_active[:, :FP_WIDTH], wn[:FP_WIDTH]
    )
    hw_tr, hw_va, hw_res_tr, hw_res_va = _emsc_region(
        X_train_raw_active[:, FP_WIDTH:], X_val_raw_active[:, FP_WIDTH:], wn[FP_WIDTH:]
    )
    X_tr_out = per_region_l2_normalize(np.concatenate([fp_tr, hw_tr], axis=1))
    X_va_out = per_region_l2_normalize(np.concatenate([fp_va, hw_va], axis=1))
    v_tr = fp_res_tr + hw_res_tr
    v_va = fp_res_va + hw_res_va
    return X_tr_out, X_va_out, v_tr, v_va


# ---------------------------------------------------------------------------
# Exact MAP-regularized GPR solvers (Homoscedastic, Additive, Bag, Heteroscedastic, Dirichlet)
# ---------------------------------------------------------------------------

def _log_prior_penalty(theta: np.ndarray, prior_std: float = SETTINGS.log_prior_std) -> float:
    if prior_std <= 0:
        return 0.0
    return float(0.5 * np.sum((theta / prior_std) ** 2))


def _exact_gp_predict(
    K_tr: np.ndarray,
    K_cr: np.ndarray,
    k_diag_te: np.ndarray,
    noise_tr: np.ndarray,
    noise_te: np.ndarray,
    y_train: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact Gaussian Process posterior returning (mean, total_std, epistemic_std, aleatoric_std)."""
    y_train = np.asarray(y_train, dtype=np.float64)
    y_mean = float(y_train.mean())
    y_scale = float(y_train.std()) or 1.0
    y_norm = (y_train - y_mean) / y_scale

    n = len(y_train)
    Sigma = K_tr + np.diag(noise_tr + SETTINGS.jitter)
    factor = cho_factor(Sigma, lower=True, check_finite=False)
    alpha = cho_solve(factor, y_norm, check_finite=False)

    mu_norm = K_cr.T @ alpha
    V = solve_triangular(factor[0], K_cr, lower=True, check_finite=False)
    epistemic_var_norm = np.maximum(k_diag_te - np.sum(V ** 2, axis=0), 1e-10)
    aleatoric_var_norm = np.maximum(noise_te, 1e-10)
    total_var_norm = epistemic_var_norm + aleatoric_var_norm

    mean = y_mean + y_scale * mu_norm
    total_std = y_scale * np.sqrt(total_var_norm)
    epistemic_std = y_scale * np.sqrt(epistemic_var_norm)
    aleatoric_std = y_scale * np.sqrt(aleatoric_var_norm)
    return mean, total_std, epistemic_std, aleatoric_std


def fit_additive_matern52_gpr(
    D_tr_blocks: list[np.ndarray],
    D_cr_blocks: list[np.ndarray],
    y_train: np.ndarray,
    *,
    v_train: np.ndarray | None = None,
    v_val: np.ndarray | None = None,
) -> dict:
    """Fit an additive Matérn-5/2 GPR over B distance blocks, optionally heteroscedastic.

    If v_train and v_val are provided (non-negative dispersion/noise covariates),
    fits Sigma_n = diag(sigma_0^2 + gamma * v_scaled) where v_scaled is standardized
    using training-fold median so gamma is dimensionless.
    """
    y_train = np.asarray(y_train, dtype=np.float64)
    y_mean = float(y_train.mean())
    y_scale = float(y_train.std()) or 1.0
    y_norm = (y_train - y_mean) / y_scale
    n = len(y_train)
    n_blocks = len(D_tr_blocks)

    hetero = v_train is not None and v_val is not None
    if hetero:
        v_tr_raw = np.maximum(np.asarray(v_train, dtype=np.float64), 0.0)
        v_va_raw = np.maximum(np.asarray(v_val, dtype=np.float64), 0.0)
        v_scale = max(float(np.median(v_tr_raw)), 1e-12)
        v_tr_s = np.clip(v_tr_raw / v_scale, 0.0, 20.0)
        v_va_s = np.clip(v_va_raw / v_scale, 0.0, 20.0)
    else:
        v_tr_s = np.zeros(n, dtype=np.float64)
        v_va_s = np.zeros(D_cr_blocks[0].shape[1], dtype=np.float64)

    def _build_cov(theta: np.ndarray, blocks: list[np.ndarray]) -> np.ndarray:
        amps = np.exp(theta[:n_blocks])
        ls = np.exp(theta[n_blocks : 2 * n_blocks])
        K = np.zeros_like(blocks[0], dtype=np.float64)
        for b in range(n_blocks):
            K += amps[b] * _matern52(blocks[b], ls[b])
        return K

    def _objective(theta: np.ndarray) -> float:
        K = _build_cov(theta, D_tr_blocks)
        sigma0 = np.exp(theta[2 * n_blocks])
        gamma = np.exp(theta[2 * n_blocks + 1]) if hetero else 0.0
        noise_vec = sigma0 + gamma * v_tr_s + SETTINGS.jitter
        Sigma = K + np.diag(noise_vec)
        try:
            factor = cho_factor(Sigma, lower=True, check_finite=False)
            alpha = cho_solve(factor, y_norm, check_finite=False)
        except np.linalg.LinAlgError:
            return 1e20
        nlml = (
            0.5 * float(y_norm @ alpha)
            + float(np.log(np.diag(factor[0])).sum())
            + 0.5 * n * np.log(2.0 * np.pi)
        )
        return nlml + _log_prior_penalty(theta)

    amp_b = tuple(np.log(SETTINGS.amplitude_bounds))
    ls_b = tuple(np.log(SETTINGS.length_scale_bounds))
    n_b = tuple(np.log(SETTINGS.noise_bounds))
    bounds = [amp_b] * n_blocks + [ls_b] * n_blocks + [n_b]
    init = np.log([1.0 / n_blocks] * n_blocks + [1.5] * n_blocks + [0.25])
    if hetero:
        bounds.append(tuple(np.log(SETTINGS.gamma_bounds)))
        init = np.append(init, np.log(0.1))

    opt = minimize(_objective, init, method=SETTINGS.optimizer, bounds=bounds)
    theta = opt.x
    amps = np.exp(theta[:n_blocks])
    ls = np.exp(theta[n_blocks : 2 * n_blocks])
    sigma0 = float(np.exp(theta[2 * n_blocks]))
    gamma = float(np.exp(theta[2 * n_blocks + 1])) if hetero else 0.0

    K_tr = _build_cov(theta, D_tr_blocks)
    K_cr = _build_cov(theta, D_cr_blocks)
    k_diag_te = np.full(D_cr_blocks[0].shape[1], float(np.sum(amps)), dtype=np.float64)
    noise_tr = sigma0 + gamma * v_tr_s
    noise_te = sigma0 + gamma * v_va_s

    mean, total_std, epi_std, alea_std = _exact_gp_predict(
        K_tr, K_cr, k_diag_te, noise_tr, noise_te, y_train
    )
    prob = np.clip(norm.sf(0.5, loc=mean, scale=np.maximum(total_std, 1e-12)), 1e-12, 1.0 - 1e-12)
    return {
        "mean": mean,
        "std": total_std,
        "epistemic_std": epi_std,
        "aleatoric_std": alea_std,
        "prob": prob,
        "amplitudes": amps,
        "length_scales": ls,
        "sigma0": sigma0,
        "gamma": gamma,
        "optimizer_success": bool(opt.success),
    }


def fit_bag_mean_embedding_gpr(
    bags_train: list[np.ndarray],
    bags_val: list[np.ndarray],
    y_train: np.ndarray,
) -> dict:
    """Fit a Mean-Embedding Matérn-5/2 set-kernel GPR over patient entry bags."""
    # Compute global scale from all pairwise distances across training bag elements
    all_tr = np.vstack(bags_train)
    D_all = _pairwise_euclidean(all_tr, all_tr)
    iu = np.triu_indices(len(all_tr), k=1)
    dist_scale = max(float(np.median(D_all[iu])), 1e-12)

    def _bag_kernel(bags_a: list[np.ndarray], bags_b: list[np.ndarray], amp: float, ls: float) -> np.ndarray:
        K = np.zeros((len(bags_a), len(bags_b)), dtype=np.float64)
        for i, ba in enumerate(bags_a):
            for j, bb in enumerate(bags_b):
                d = _pairwise_euclidean(ba, bb) / dist_scale
                K[i, j] = amp * float(np.mean(_matern52(d, ls)))
        return K

    y_train = np.asarray(y_train, dtype=np.float64)
    y_mean = float(y_train.mean())
    y_scale = float(y_train.std()) or 1.0
    y_norm = (y_train - y_mean) / y_scale
    n = len(y_train)

    def _objective(theta: np.ndarray) -> float:
        amp, ls, noise = np.exp(theta)
        K = _bag_kernel(bags_train, bags_train, amp, ls)
        Sigma = K + (noise + SETTINGS.jitter) * np.eye(n)
        try:
            factor = cho_factor(Sigma, lower=True, check_finite=False)
            alpha = cho_solve(factor, y_norm, check_finite=False)
        except np.linalg.LinAlgError:
            return 1e20
        nlml = (
            0.5 * float(y_norm @ alpha)
            + float(np.log(np.diag(factor[0])).sum())
            + 0.5 * n * np.log(2.0 * np.pi)
        )
        return nlml + _log_prior_penalty(theta)

    bounds = [
        tuple(np.log(SETTINGS.amplitude_bounds)),
        tuple(np.log(SETTINGS.length_scale_bounds)),
        tuple(np.log(SETTINGS.noise_bounds)),
    ]
    opt = minimize(_objective, np.log([1.0, 1.5, 0.25]), method=SETTINGS.optimizer, bounds=bounds)
    amp, ls, noise = np.exp(opt.x)

    K_tr = _bag_kernel(bags_train, bags_train, amp, ls)
    K_cr = _bag_kernel(bags_train, bags_val, amp, ls)
    # Self-similarity of each validation bag (diagonal of K_test_test)
    k_diag_te = np.array([
        amp * float(np.mean(_matern52(_pairwise_euclidean(b, b) / dist_scale, ls)))
        for b in bags_val
    ], dtype=np.float64)

    mean, total_std, epi_std, alea_std = _exact_gp_predict(
        K_tr, K_cr, k_diag_te,
        np.full(n, noise, dtype=np.float64),
        np.full(len(bags_val), noise, dtype=np.float64),
        y_train,
    )
    prob = np.clip(norm.sf(0.5, loc=mean, scale=np.maximum(total_std, 1e-12)), 1e-12, 1.0 - 1e-12)
    return {
        "mean": mean,
        "std": total_std,
        "epistemic_std": epi_std,
        "aleatoric_std": alea_std,
        "prob": prob,
        "amplitudes": np.array([amp]),
        "length_scales": np.array([ls]),
        "sigma0": float(noise),
        "gamma": 0.0,
        "optimizer_success": bool(opt.success),
    }


def fit_dirichlet_additive_gpr(
    D_tr_blocks: list[np.ndarray],
    D_cr_blocks: list[np.ndarray],
    y_train: np.ndarray,
    *,
    alpha_eps: float = 0.1,
    v_train: np.ndarray | None = None,
    v_val: np.ndarray | None = None,
) -> dict:
    """Dirichlet-Based Exact GPR (Milios et al., NeurIPS 2018) on additive Matérn-5/2 blocks.

    Maps binary labels y in {0, 1} to Dirichlet concentration alpha_{i,c} = alpha_eps + I(y_i = c),
    moment-matches Gamma(alpha_{i,c}, 1) to LogNormal(y_tilde_{i,c}, sigma_tilde_{i,c}^2),
    and solves exact closed-form heteroscedastic GPR per class c in {0, 1}.

    Exact marginalized probabilities p* = E[sigmoid(f_{*,1} - f_{*,0})] and epistemic
    uncertainty are computed via 32-point Gauss-Hermite quadrature.
    """
    y_int = np.asarray(y_train, dtype=int)
    n = len(y_int)
    n_val = D_cr_blocks[0].shape[1]
    n_blocks = len(D_tr_blocks)

    hetero = v_train is not None and v_val is not None
    if hetero:
        v_tr_raw = np.maximum(np.asarray(v_train, dtype=np.float64), 0.0)
        v_va_raw = np.maximum(np.asarray(v_val, dtype=np.float64), 0.0)
        v_scale = max(float(np.median(v_tr_raw)), 1e-12)
        v_tr_s = np.clip(v_tr_raw / v_scale, 0.0, 20.0)
        v_va_s = np.clip(v_va_raw / v_scale, 0.0, 20.0)
    else:
        v_tr_s = np.zeros(n, dtype=np.float64)
        v_va_s = np.zeros(n_val, dtype=np.float64)

    # Moment-matched log-normal targets and exact heteroscedastic variances for c=0 and c=1
    y_tildes = []
    s2_tildes = []
    for c in (0, 1):
        alpha_c = alpha_eps + (y_int == c).astype(np.float64)
        s2_c = np.log(1.0 + 1.0 / alpha_c)
        yt_c = np.log(alpha_c) - 0.5 * s2_c
        y_tildes.append(yt_c)
        s2_tildes.append(s2_c)

    def _build_cov(theta: np.ndarray, blocks: list[np.ndarray]) -> np.ndarray:
        amps = np.exp(theta[:n_blocks])
        ls = np.exp(theta[n_blocks : 2 * n_blocks])
        K = np.zeros_like(blocks[0], dtype=np.float64)
        for b in range(n_blocks):
            K += amps[b] * _matern52(blocks[b], ls[b])
        return K

    # Share kernel hyperparameters across the two symmetric binary latent GPs
    def _objective(theta: np.ndarray) -> float:
        K = _build_cov(theta, D_tr_blocks)
        gamma = np.exp(theta[2 * n_blocks]) if hetero else 0.0
        total_nlml = 0.0
        for c in (0, 1):
            yt = y_tildes[c]
            yt_centered = yt - yt.mean()
            noise_vec = s2_tildes[c] + gamma * v_tr_s + SETTINGS.jitter
            Sigma = K + np.diag(noise_vec)
            try:
                factor = cho_factor(Sigma, lower=True, check_finite=False)
                alpha_sol = cho_solve(factor, yt_centered, check_finite=False)
            except np.linalg.LinAlgError:
                return 1e20
            total_nlml += (
                0.5 * float(yt_centered @ alpha_sol)
                + float(np.log(np.diag(factor[0])).sum())
                + 0.5 * n * np.log(2.0 * np.pi)
            )
        return total_nlml + _log_prior_penalty(theta)

    amp_b = tuple(np.log((0.1, 30.0)))
    ls_b = tuple(np.log(SETTINGS.length_scale_bounds))
    bounds = [amp_b] * n_blocks + [ls_b] * n_blocks
    init = np.log([2.0 / n_blocks] * n_blocks + [1.5] * n_blocks)
    if hetero:
        bounds.append(tuple(np.log(SETTINGS.gamma_bounds)))
        init = np.append(init, np.log(0.1))

    opt = minimize(_objective, init, method=SETTINGS.optimizer, bounds=bounds)
    theta = opt.x
    amps = np.exp(theta[:n_blocks])
    ls = np.exp(theta[n_blocks : 2 * n_blocks])
    gamma = float(np.exp(theta[2 * n_blocks])) if hetero else 0.0

    K_tr = _build_cov(theta, D_tr_blocks)
    K_cr = _build_cov(theta, D_cr_blocks)
    k_diag = float(np.sum(amps))

    mu_c, var_c = [], []
    for c in (0, 1):
        yt = y_tildes[c]
        yt_mean = float(yt.mean())
        noise_vec = s2_tildes[c] + gamma * v_tr_s + SETTINGS.jitter
        Sigma = K_tr + np.diag(noise_vec)
        factor = cho_factor(Sigma, lower=True, check_finite=False)
        alpha_sol = cho_solve(factor, yt - yt_mean, check_finite=False)
        mu_te = yt_mean + (K_cr.T @ alpha_sol)
        V = solve_triangular(factor[0], K_cr, lower=True, check_finite=False)
        epi_var = np.maximum(k_diag - np.sum(V ** 2, axis=0), 1e-10)
        mu_c.append(mu_te)
        var_c.append(epi_var + gamma * v_va_s)

    # Exact log-odds Gaussian posterior z* = f_{*,1} - f_{*,0}
    z_mean = mu_c[1] - mu_c[0]
    z_var = var_c[1] + var_c[0]
    z_std = np.sqrt(np.maximum(z_var, 1e-10))

    # Gauss-Hermite integration for E[sigmoid(z*)] and Var[sigmoid(z*)]
    z_grid = z_mean[:, None] + np.sqrt(2.0) * z_std[:, None] * _GH_NODES[None, :]
    p_grid = expit(z_grid)
    prob = np.clip(p_grid @ _GH_WEIGHTS, 1e-12, 1.0 - 1e-12)
    prob_var_epistemic = np.maximum(((p_grid - prob[:, None]) ** 2) @ _GH_WEIGHTS, 1e-12)
    # Aleatoric Bernoulli variance E[p(1-p)]
    prob_var_aleatoric = np.maximum((p_grid * (1.0 - p_grid)) @ _GH_WEIGHTS, 1e-12)
    total_std = np.sqrt(prob_var_epistemic + prob_var_aleatoric)

    return {
        "mean": prob,
        "std": total_std,
        "epistemic_std": np.sqrt(prob_var_epistemic),
        "aleatoric_std": np.sqrt(prob_var_aleatoric),
        "prob": prob,
        "amplitudes": amps,
        "length_scales": ls,
        "sigma0": float(alpha_eps),
        "gamma": gamma,
        "optimizer_success": bool(opt.success),
    }


# ---------------------------------------------------------------------------
# Uncertainty & Calibration Metrics
# ---------------------------------------------------------------------------

def adaptive_ece(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 8) -> float:
    """Equal-mass Adaptive Expected Calibration Error."""
    y = np.asarray(y_true, dtype=np.float64)
    p = np.asarray(probs, dtype=np.float64)
    order = np.argsort(p)
    y_s, p_s = y[order], p[order]
    bins = np.array_split(np.arange(len(y)), min(n_bins, len(y)))
    ece = 0.0
    for idx in bins:
        if len(idx) == 0:
            continue
        ece += (len(idx) / len(y)) * abs(float(y_s[idx].mean()) - float(p_s[idx].mean()))
    return float(ece)


def selective_abstention_metrics(
    y_true: np.ndarray,
    probs: np.ndarray,
    uncertainty: np.ndarray,
    *,
    defer_fraction: float = 0.20,
) -> tuple[float, float]:
    """Compute AURC (Area Under Risk-Coverage curve) and accuracy at 80% coverage.

    Patients are sorted from lowest to highest predictive uncertainty; abstaining
    on the most uncertain `defer_fraction` should reduce error rate if uncertainty
    is informative.
    """
    y = np.asarray(y_true, dtype=int)
    preds = (np.asarray(probs) >= 0.5).astype(int)
    errors = (preds != y).astype(np.float64)
    order = np.argsort(np.asarray(uncertainty, dtype=np.float64))
    err_sorted = errors[order]
    n = len(y)
    coverages = np.arange(1, n + 1) / n
    risks = np.cumsum(err_sorted) / np.arange(1, n + 1)
    aurc = float(np.trapezoid(risks, coverages))
    keep_n = max(1, int(round((1.0 - defer_fraction) * n)))
    acc_at_80 = float(1.0 - err_sorted[:keep_n].mean())
    return aurc, acc_at_80


def summarize_oof_predictions(
    y_true: np.ndarray,
    oof_mean: np.ndarray,
    oof_std: np.ndarray,
    oof_epi: np.ndarray,
    oof_alea: np.ndarray,
    oof_prob: np.ndarray,
) -> dict:
    """Compute unified discrimination, regression, calibration, and uncertainty metrics."""
    y = np.asarray(y_true, dtype=int)
    p = np.clip(np.asarray(oof_prob, dtype=np.float64), 1e-12, 1.0 - 1e-12)
    mu = np.asarray(oof_mean, dtype=np.float64)
    sd = np.maximum(np.asarray(oof_std, dtype=np.float64), 1e-12)
    preds = (p >= 0.5).astype(int)

    z90 = 1.6448536269514722
    cov90 = float(np.mean((y >= mu - z90 * sd) & (y <= mu + z90 * sd)))
    width90 = float(np.mean(2.0 * z90 * sd))
    nlpd = float(np.mean(0.5 * np.log(2.0 * np.pi * sd ** 2) + 0.5 * ((y - mu) / sd) ** 2))

    # For selective abstention, rank by predictive entropy or total std
    aurc, acc80 = selective_abstention_metrics(y, p, sd, defer_fraction=0.20)
    epi_share = float(np.mean((oof_epi ** 2) / np.maximum(oof_epi ** 2 + oof_alea ** 2, 1e-12)))

    return {
        "roc_auc": float(roc_auc_score(y, p)),
        "accuracy": float(accuracy_score(y, preds)),
        "balanced_accuracy": float(balanced_accuracy_score(y, preds)),
        "brier": float(np.mean((p - y) ** 2)),
        "log_loss": float(log_loss(y, p, labels=[0, 1])),
        "ece": adaptive_ece(y, p),
        "rmse": float(np.sqrt(mean_squared_error(y, mu))),
        "mae": float(mean_absolute_error(y, mu)),
        "nlpd": nlpd,
        "coverage_90": cov90,
        "width_90": width90,
        "aurc": aurc,
        "acc_at_80_cov": acc80,
        "epistemic_var_share": epi_share,
    }


# ---------------------------------------------------------------------------
# All 10 Approach Runners (Single Fold)
# ---------------------------------------------------------------------------

def _pca_distance_blocks(
    X_tr: np.ndarray,
    X_va: np.ndarray,
    n_components: int,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    k = min(n_components, X_tr.shape[0] - 1, X_tr.shape[1])
    pca = PCA(n_components=k, svd_solver="full").fit(X_tr)
    Z_tr = pca.transform(X_tr)
    Z_va = pca.transform(X_va)
    d_tr = _pairwise_euclidean(Z_tr, Z_tr)
    d_cr = _pairwise_euclidean(Z_tr, Z_va)
    d_tr_s, d_cr_s, _, _ = _median_scale_distances(d_tr, d_cr)
    return [d_tr_s], [d_cr_s]


def _select_pca_k_inner_cv(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    *,
    k_grid: Sequence[int] = (4, 6, 8),
    seed: int = 42,
) -> int:
    """Select PCA component count K strictly inside the training fold via 3-fold CV (by Brier)."""
    inner_cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
    best_k, best_score = k_grid[0], np.inf
    for k in k_grid:
        probs_inner = np.zeros(len(y_tr), dtype=np.float64)
        for itr, iva in inner_cv.split(np.zeros(len(y_tr)), y_tr):
            d_tr_b, d_cr_b = _pca_distance_blocks(X_tr[itr], X_tr[iva], n_components=k)
            out = fit_additive_matern52_gpr(d_tr_b, d_cr_b, y_tr[itr])
            probs_inner[iva] = out["prob"]
        score = float(np.mean((probs_inner - y_tr) ** 2))
        if score < best_score:
            best_score = score
            best_k = k
    return int(best_k)


APPROACH_SPECS = (
    ("A1", "Track A (APOLLO)", "A1: Region-Aware SavGol 1st Deriv + Fold PCA + Matern-5/2"),
    ("A2", "Track A (APOLLO)", "A2: Per-Region L2 + 4-Block Biochemical Additive Matern-5/2"),
    ("A3", "Track A (APOLLO)", "A3: Entry-Bag Fold PCA-8 + Mean-Embedding Matern-5/2"),
    ("A4", "Track A (APOLLO)", "A4: Spherical-Spread Heteroscedastic Matern-5/2"),
    ("A5", "Track A (APOLLO)", "A5: 2-Region Additive Dirichlet-Based Exact GPR"),
    ("R1", "Track B (Raw)", "R1: Despiked + Gentle IModPoly (No Clip) + Fold PCA + Matern-5/2"),
    ("R2", "Track B (Raw)", "R2: Baseline-Free Raw SavGol 1st Deriv + 4-Block Additive Matern-5/2"),
    ("R3", "Track B (Raw)", "R3: Fold-Internal EMSC + Heteroscedastic Matern-5/2"),
    ("R4", "Track B (Raw)", "R4: Silent-Region SNR-Weighted + Physics-Noise Heteroscedastic GPR"),
    ("R5", "Track B (Raw)", "R5: Two-Stage GP (1D GP Spectral Decomp -> Dirichlet 2-Region GPR)"),
)


def run_single_fold_approach(
    code: str,
    bundle: dict,
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
    *,
    seed: int = 42,
) -> dict:
    """Execute one leakage-free train/val fold for approach `code` in {A1..A5, R1..R5}."""
    y_tr = bundle["y"][tr_idx]
    two_regs = two_region_blocks()
    core_regs = core_biochemical_blocks()

    if code == "A1":
        X = bundle["X_a1_deriv_l2"]
        k_opt = _select_pca_k_inner_cv(X[tr_idx], y_tr, k_grid=(4, 6, 8), seed=seed)
        d_tr, d_cr = _pca_distance_blocks(X[tr_idx], X[va_idx], n_components=k_opt)
        return fit_additive_matern52_gpr(d_tr, d_cr, y_tr)

    if code == "A2":
        X = bundle["X_a2_per_region_l2"]
        d_tr, d_cr = _block_distance_matrices(X[tr_idx], X[va_idx], core_regs)
        return fit_additive_matern52_gpr(d_tr, d_cr, y_tr)

    if code == "A3":
        bags = bundle["a_entry_bags"]
        tr_bags_raw = [bags[i] for i in tr_idx]
        va_bags_raw = [bags[i] for i in va_idx]
        # Fit PCA strictly on training bag entries
        all_tr_entries = np.vstack(tr_bags_raw)
        k = min(8, len(all_tr_entries) - 1, all_tr_entries.shape[1])
        pca = PCA(n_components=k, svd_solver="full").fit(all_tr_entries)
        tr_bags_z = [pca.transform(b) for b in tr_bags_raw]
        va_bags_z = [pca.transform(b) for b in va_bags_raw]
        return fit_bag_mean_embedding_gpr(tr_bags_z, va_bags_z, y_tr)

    if code == "A4":
        X = bundle["X_a_apollo_mean"]
        v = bundle["v_a_spherical"]
        d_tr, d_cr = _pca_distance_blocks(X[tr_idx], X[va_idx], n_components=6)
        return fit_additive_matern52_gpr(d_tr, d_cr, y_tr, v_train=v[tr_idx], v_val=v[va_idx])

    if code == "A5":
        X = bundle["X_a2_per_region_l2"]
        d_tr, d_cr = _block_distance_matrices(X[tr_idx], X[va_idx], two_regs)
        return fit_dirichlet_additive_gpr(d_tr, d_cr, y_tr, alpha_eps=0.1)

    if code == "R1":
        X = bundle["X_r1_gentle_l2"]
        k_opt = _select_pca_k_inner_cv(X[tr_idx], y_tr, k_grid=(4, 6, 8), seed=seed)
        d_tr, d_cr = _pca_distance_blocks(X[tr_idx], X[va_idx], n_components=k_opt)
        return fit_additive_matern52_gpr(d_tr, d_cr, y_tr)

    if code == "R2":
        X = bundle["X_r2_raw_deriv_l2"]
        d_tr, d_cr = _block_distance_matrices(X[tr_idx], X[va_idx], core_regs)
        return fit_additive_matern52_gpr(d_tr, d_cr, y_tr)

    if code == "R3":
        X_raw = bundle["X_r3_raw_active_mean"]
        X_tr_e, X_va_e, v_tr_e, v_va_e = fit_apply_emsc_fold(X_raw[tr_idx], X_raw[va_idx], poly_degree=3)
        d_tr, d_cr = _pca_distance_blocks(X_tr_e, X_va_e, n_components=6)
        return fit_additive_matern52_gpr(d_tr, d_cr, y_tr, v_train=v_tr_e, v_val=v_va_e)

    if code == "R4":
        X = bundle["X_r4_snr_weighted_l2"]
        v = bundle["v_r4_inv_snr2"]
        d_tr, d_cr = _block_distance_matrices(X[tr_idx], X[va_idx], two_regs)
        return fit_additive_matern52_gpr(d_tr, d_cr, y_tr, v_train=v[tr_idx], v_val=v[va_idx])

    if code == "R5":
        X = bundle["X_r5_gp1_peak_l2"]
        v = bundle["v_r5_gp1_relvar"]
        d_tr, d_cr = _block_distance_matrices(X[tr_idx], X[va_idx], two_regs)
        return fit_dirichlet_additive_gpr(
            d_tr, d_cr, y_tr, alpha_eps=0.1, v_train=v[tr_idx], v_val=v[va_idx]
        )

    raise ValueError(f"Unknown approach code: {code!r}")


def run_side_by_side_benchmark(
    bundle: dict,
    *,
    seeds: Sequence[int] = (42, 101, 202),
    n_splits: int = 5,
    approaches: Sequence[tuple[str, str, str]] = APPROACH_SPECS,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run all 10 GPR approaches across repeated patient-stratified 5-fold CV.

    Returns (summary_df, by_seed_df, oof_predictions_df).
    """
    patient_ids = np.asarray(bundle["patient_ids"], dtype=int)
    y = np.asarray(bundle["y"], dtype=int)
    n_patients = len(patient_ids)

    seed_rows = []
    pred_rows = []

    for code, track, label in approaches:
        for seed in seeds:
            cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=int(seed))
            oof_mean = np.zeros(n_patients, dtype=np.float64)
            oof_std = np.zeros(n_patients, dtype=np.float64)
            oof_epi = np.zeros(n_patients, dtype=np.float64)
            oof_alea = np.zeros(n_patients, dtype=np.float64)
            oof_prob = np.zeros(n_patients, dtype=np.float64)
            all_converged = True

            for fold_idx, (tr_idx, va_idx) in enumerate(cv.split(np.zeros(n_patients), y), start=1):
                if np.intersect1d(patient_ids[tr_idx], patient_ids[va_idx]).size:
                    raise AssertionError("Patient leakage detected!")
                out = run_single_fold_approach(code, bundle, tr_idx, va_idx, seed=int(seed) + fold_idx)
                oof_mean[va_idx] = out["mean"]
                oof_std[va_idx] = out["std"]
                oof_epi[va_idx] = out["epistemic_std"]
                oof_alea[va_idx] = out["aleatoric_std"]
                oof_prob[va_idx] = out["prob"]
                all_converged = all_converged and bool(out["optimizer_success"])

            metrics = summarize_oof_predictions(y, oof_mean, oof_std, oof_epi, oof_alea, oof_prob)
            seed_rows.append({
                "code": code,
                "track": track,
                "label": label,
                "seed": int(seed),
                "all_folds_converged": all_converged,
                **metrics,
            })
            for i in range(n_patients):
                pred_rows.append({
                    "code": code,
                    "track": track,
                    "seed": int(seed),
                    "patient_id": int(patient_ids[i]),
                    "y_true": int(y[i]),
                    "oof_mean": float(oof_mean[i]),
                    "oof_std": float(oof_std[i]),
                    "oof_epistemic_std": float(oof_epi[i]),
                    "oof_aleatoric_std": float(oof_alea[i]),
                    "oof_prob": float(oof_prob[i]),
                })

    by_seed_df = pd.DataFrame(seed_rows)
    pred_df = pd.DataFrame(pred_rows)

    metric_cols = [
        "roc_auc", "accuracy", "balanced_accuracy", "brier", "log_loss", "ece",
        "rmse", "mae", "nlpd", "coverage_90", "width_90", "aurc", "acc_at_80_cov",
        "epistemic_var_share",
    ]
    summary_rows = []
    for code, track, label in approaches:
        sub = by_seed_df[by_seed_df["code"] == code]
        row = {"code": code, "track": track, "label": label}
        for col in metric_cols:
            row[f"{col}_mean"] = float(sub[col].mean())
            row[f"{col}_std"] = float(sub[col].std(ddof=0))
        summary_rows.append(row)
    summary_df = pd.DataFrame(summary_rows)
    return summary_df, by_seed_df, pred_df
