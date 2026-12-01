"""Nested patient-level GPR experiments for preprocessing and model selection.

All preprocessing/model candidates are compared inside the inner CV loop. The
outer held-out patients are used only for the final evaluation of the complete
selection procedure. The Gaussian-process regression target is the binary IDH
label encoded as 0/1; posterior threshold probabilities are diagnostics, not
automatically calibrated clinical probabilities.
"""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.optimize import minimize
from scipy.stats import norm, t as student_t
from sklearn.decomposition import PCA
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    log_loss,
    mean_absolute_error,
    mean_squared_error,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from .gpr_followup import (
    _fit_precomputed_gp,
    _kernel,
    _patient_pc_spread,
    _student_t_irls,
)
from .model_diagnostics import fit_with_convergence_diagnostics
from .model_config import ADDITIVE_KERNEL_CONFIG, GPR_CONFIG


BASE_MODELS = (
    ("mean_pca8_ard", "Patient mean, PCA 8, ARD RBF", "mean", 8, "ard", "gaussian"),
    ("mean_pca8_iso", "Patient mean, PCA 8, isotropic RBF", "mean", 8, "iso", "gaussian"),
    ("mean_pca12_iso", "Patient mean, PCA 12, isotropic RBF", "mean", 12, "iso", "gaussian"),
    ("entry_bag_pca8", "Entry bag, PCA 8, mean-embedding RBF", "bag", 8, "iso", "gaussian"),
    ("first_band_only", "Patient mean, first-region spectral RBF", "band", None, "band1", "gaussian"),
    ("second_band_only", "Patient mean, second-region spectral RBF", "band", None, "band2", "gaussian"),
    ("two_band_additive", "Patient mean, additive two-region spectral RBF", "band", None, "additive", "gaussian"),
    ("mean_pca8_student_t", "Patient mean, PCA 8, ARD RBF, Student-t IRLS", "mean", 8, "ard", "student_t"),
)
HETEROSCEDASTIC_PREPROCESSING = {
    "APOLLO current",
    "APOLLO + Savitzky-Golay first derivative",
}
N_BAND_1 = 803  # first retained APOLLO channel interval, inferred from raw cuts


def _validate_patient_rows(features: dict) -> tuple[np.ndarray, np.ndarray]:
    """Require exactly one feature row and one binary label per patient."""
    patient_ids = np.asarray(features["patient_ids"])
    y = np.asarray(features["y"], dtype=int)
    if patient_ids.ndim != 1 or y.ndim != 1 or len(patient_ids) != len(y):
        raise ValueError("patient_ids and y must be matching one-dimensional arrays.")
    if len(np.unique(patient_ids)) != len(patient_ids):
        raise ValueError("Nested CV requires exactly one feature row per unique patient.")
    if not np.isin(y, [0, 1]).all() or len(np.unique(y)) != 2:
        raise ValueError("Nested CV requires both binary IDH targets encoded as 0/1.")
    n_patients = len(patient_ids)
    for name, values in features["X_by_variant"].items():
        matrix = np.asarray(values)
        if matrix.ndim != 2 or matrix.shape[0] != n_patients:
            raise ValueError(f"{name}: expected one two-dimensional feature row per patient.")
        if not np.isfinite(matrix).all():
            raise ValueError(f"{name}: feature matrix contains NaN or Inf values.")
    for name, bags in features.get("entry_bags_by_variant", {}).items():
        if len(bags) != n_patients:
            raise ValueError(f"{name}: expected one entry bag per patient.")
        for patient_id, bag in zip(patient_ids, bags):
            values = np.asarray(bag)
            if values.ndim != 2 or values.shape[0] < 1 or not np.isfinite(values).all():
                raise ValueError(f"{name}: invalid entry bag for patient {patient_id}.")
    return patient_ids, y


def _patient_stratified_splits(
    patient_ids: np.ndarray,
    y: np.ndarray,
    *,
    n_splits: int,
    seed: int,
):
    """Yield stratified folds and assert patient IDs are disjoint per fold."""
    patient_ids = np.asarray(patient_ids)
    y = np.asarray(y, dtype=int)
    if len(np.unique(patient_ids)) != len(patient_ids):
        raise ValueError("Patient-level splitting received repeated patient IDs.")
    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=int(seed))
    for train, valid in splitter.split(np.zeros(len(y)), y):
        if np.intersect1d(patient_ids[train], patient_ids[valid]).size:
            raise AssertionError("Patient leakage detected between train and validation folds.")
        yield train, valid


def candidate_grid(features: dict, pixel_groups_by_variant: dict | None = None) -> list[dict]:
    """Build the fixed inner-CV candidate set used for this exploratory run."""
    candidates = []
    for preprocessing in features["X_by_variant"]:
        for model_id, label, representation, n_components, kernel, likelihood in BASE_MODELS:
            candidates.append({
                "preprocessing": preprocessing,
                "model_id": model_id,
                "model": label,
                "representation": representation,
                "n_components": n_components,
                "kernel": kernel,
                "likelihood": likelihood,
            })
        if (
            pixel_groups_by_variant is not None
            and preprocessing in HETEROSCEDASTIC_PREPROCESSING
            and preprocessing in pixel_groups_by_variant
        ):
            candidates.append({
                "preprocessing": preprocessing,
                "model_id": "mean_pca8_heteroscedastic",
                "model": "Patient mean, PCA 8, ARD RBF, spread-proxy noise",
                "representation": "mean",
                "n_components": 8,
                "kernel": "ard",
                "likelihood": "heteroscedastic",
            })
    for index, candidate in enumerate(candidates):
        candidate["candidate_id"] = f"{index:02d}::{candidate['preprocessing']}::{candidate['model_id']}"
    return candidates


def candidate_family(candidate: dict) -> str:
    """Return the predeclared model family used for paired nested comparisons."""
    if candidate["likelihood"] == "student_t":
        return "robust_student_t"
    if candidate["likelihood"] == "heteroscedastic":
        return "spread_proxy_heteroscedastic"
    if candidate["representation"] == "bag":
        return "patient_entry_bag"
    if candidate["representation"] == "band":
        return {
            "first_band_only": "first_region_only",
            "second_band_only": "second_region_only",
            "two_band_additive": "two_region_additive",
        }[candidate["model_id"]]
    return "patient_mean_gaussian"


def _pairwise_band_distances(X_a: np.ndarray, X_b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mean squared distances in the two retained spectral intervals."""
    first_a, second_a = X_a[:, :N_BAND_1], X_a[:, N_BAND_1:]
    first_b, second_b = X_b[:, :N_BAND_1], X_b[:, N_BAND_1:]
    d_first = np.mean((first_a[:, None, :] - first_b[None, :, :]) ** 2, axis=2)
    d_second = np.mean((second_a[:, None, :] - second_b[None, :, :]) ** 2, axis=2)
    return d_first, d_second


def _fit_spectral_region_gp(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_valid: np.ndarray,
    regions: tuple[int, ...],
):
    """Fit a one- or two-region RBF covariance using training patients only."""
    if not regions or any(region not in (1, 2) for region in regions) or len(set(regions)) != len(regions):
        raise ValueError("regions must be a nonempty subset of (1, 2) without duplicates.")
    y_train = np.asarray(y_train, dtype=float)
    y_mean = float(y_train.mean())
    y_scale = float(y_train.std()) or 1.0
    y_normalized = (y_train - y_mean) / y_scale
    d1_train, d2_train = _pairwise_band_distances(X_train, X_train)
    d1_cross, d2_cross = _pairwise_band_distances(X_train, X_valid)
    raw_distances = {1: (d1_train, d1_cross), 2: (d2_train, d2_cross)}
    scaled_distances = {}
    upper_triangle = np.triu_indices(len(X_train), k=1)
    for region in regions:
        train_distance, cross_distance = raw_distances[region]
        distance_scale = max(float(np.median(train_distance[upper_triangle])), 1e-12)
        scaled_distances[region] = (train_distance / distance_scale, cross_distance / distance_scale)

    component_count = len(regions)

    def covariance(theta, which):
        amplitudes = np.exp(theta[:component_count])
        lengths = np.exp(theta[component_count : 2 * component_count])
        result = np.zeros_like(scaled_distances[regions[0]][which])
        for index, region in enumerate(regions):
            result += amplitudes[index] * np.exp(
                -0.5 * scaled_distances[region][which] / lengths[index] ** 2
            )
        return result

    def objective(theta):
        signal = covariance(theta, 0)
        noise = np.exp(theta[-1])
        matrix = signal + (noise + 1e-8) * np.eye(len(y_train))
        try:
            factor = cho_factor(matrix, lower=True, check_finite=False)
            alpha = cho_solve(factor, y_normalized, check_finite=False)
        except np.linalg.LinAlgError:
            return 1e20
        return float(
            0.5 * y_normalized @ alpha
            + np.log(np.diag(factor[0])).sum()
            + 0.5 * len(y_train) * np.log(2 * np.pi)
        )

    initial = np.log(
        [ADDITIVE_KERNEL_CONFIG.amplitude_initial] * component_count
        + [ADDITIVE_KERNEL_CONFIG.length_scale_initial] * component_count
        + [ADDITIVE_KERNEL_CONFIG.noise_variance_initial]
    )
    amplitude_bounds = tuple(np.log(ADDITIVE_KERNEL_CONFIG.amplitude_bounds))
    length_scale_bounds = tuple(np.log(ADDITIVE_KERNEL_CONFIG.length_scale_bounds))
    noise_bounds = tuple(np.log(ADDITIVE_KERNEL_CONFIG.noise_variance_bounds))
    bounds = (
        [amplitude_bounds] * component_count
        + [length_scale_bounds] * component_count
        + [noise_bounds]
    )
    optimum = minimize(
        objective,
        initial,
        method=ADDITIVE_KERNEL_CONFIG.optimizer,
        bounds=bounds,
    )
    theta = optimum.x
    parameters = np.exp(theta)
    amplitudes = parameters[:component_count]
    lengths = parameters[component_count : 2 * component_count]
    noise = parameters[-1]
    train_cov = covariance(theta, 0) + (noise + 1e-8) * np.eye(len(y_train))
    factor = cho_factor(train_cov, lower=True, check_finite=False)
    alpha = cho_solve(factor, y_normalized, check_finite=False)
    cross_cov = covariance(theta, 1)
    projected = solve_triangular(factor[0], cross_cov, lower=True, check_finite=False)
    variance = np.maximum(np.sum(amplitudes) + noise - np.sum(projected**2, axis=0), 1e-10)
    mean = y_mean + y_scale * (cross_cov.T @ alpha)
    std = y_scale * np.sqrt(variance)
    details = {
        "kernel_components": "+".join(f"band{region}" for region in regions),
        "noise_variance": float(noise),
        "negative_log_marginal_likelihood": float(optimum.fun),
        "optimizer_success": bool(optimum.success),
        "optimizer_message": str(optimum.message),
        "parameters_at_bound": int(sum(
            np.isclose(value, bound, atol=0.05, rtol=0.0)
            for value, pair in zip(theta, bounds)
            for bound in pair
        )),
        "mean_function": "empirical training-target mean",
        "predictive_uncertainty": "observation-level, includes learned noise variance",
    }
    amplitude_total = float(np.sum(amplitudes))
    for index, region in enumerate(regions):
        details[f"band{region}_amplitude"] = float(amplitudes[index])
        details[f"band{region}_amplitude_fraction"] = float(amplitudes[index] / amplitude_total)
        details[f"band{region}_length_scale_normalized"] = float(lengths[index])
        details[f"band{region}_length_scale_at_lower_bound"] = bool(np.isclose(
            theta[component_count + index],
            np.log(ADDITIVE_KERNEL_CONFIG.length_scale_bounds[0]),
            rtol=0.0,
            atol=0.05,
        ))
        details[f"band{region}_length_scale_at_upper_bound"] = bool(np.isclose(
            theta[component_count + index],
            np.log(ADDITIVE_KERNEL_CONFIG.length_scale_bounds[1]),
            rtol=0.0,
            atol=0.05,
        ))
    details["band1_amplitude_fraction"] = details.get("band1_amplitude_fraction", 0.0)
    return mean, std, details


def _fit_predict_fold(
    features: dict,
    candidate: dict,
    train_positions: np.ndarray,
    valid_positions: np.ndarray,
    seed: int,
    pixel_groups_by_variant: dict | None = None,
    include_details: bool = False,
) -> dict:
    """Fit one candidate using training patients only and predict held-out patients."""
    preprocessing = candidate["preprocessing"]
    X = np.asarray(features["X_by_variant"][preprocessing], dtype=float)
    y = np.asarray(features["y"], dtype=int)
    X_train, X_valid = X[train_positions], X[valid_positions]
    y_train = y[train_positions]
    representation = candidate["representation"]

    if representation == "band":
        region_map = {"band1": (1,), "band2": (2,), "additive": (1, 2)}
        mean, scale, details = _fit_spectral_region_gp(
            X_train, y_train, X_valid, region_map[candidate["kernel"]]
        )
        return {"mean": mean, "scale": scale, "distribution": "normal", "details": details}

    n_components = int(candidate["n_components"])
    pca = PCA(n_components=n_components, svd_solver="full").fit(X_train)
    Z_train = pca.transform(X_train)
    Z_valid = pca.transform(X_valid)

    if representation == "bag":
        scaler = StandardScaler().fit(Z_train)
        Z_train = scaler.transform(Z_train)
        Z_valid = scaler.transform(Z_valid)
        entry_bags = features["entry_bags_by_variant"][preprocessing]
        embedded_bags = [scaler.transform(pca.transform(np.asarray(bag, dtype=float))) for bag in entry_bags]
        mean, scale, details = _fit_precomputed_gp(
            [embedded_bags[position] for position in train_positions],
            [embedded_bags[position] for position in valid_positions],
            y_train,
        )
        return {"mean": mean, "scale": scale, "distribution": "normal", "details": details}

    is_ard = candidate["kernel"] == "ard"
    gp = GaussianProcessRegressor(
        kernel=_kernel(n_components, ard=is_ard),
        alpha=GPR_CONFIG.alpha_jitter,
        normalize_y=GPR_CONFIG.normalize_y,
        n_restarts_optimizer=GPR_CONFIG.n_restarts_optimizer,
        random_state=int(seed),
    )
    gp, gp_diagnostics = fit_with_convergence_diagnostics(gp, Z_train, y_train)

    if candidate["likelihood"] == "student_t":
        mean, scale, weights, noise = _student_t_irls(
            Z_train, y_train, Z_valid, gp, df=4.0, max_iter=10
        )
        details = {
            "noise_variance": float(noise),
            "robust_weights": weights,
            "kernel": str(gp.kernel_),
            "log_marginal_likelihood": float(gp.log_marginal_likelihood_value_),
            **gp_diagnostics,
            "mean_function": "empirical training-target mean",
            "predictive_uncertainty": "Student-t IRLS scale includes approximate observation noise",
        }
        return {"mean": mean, "scale": scale, "distribution": "student_t", "df": 4.0, "details": details}

    if candidate["likelihood"] == "heteroscedastic":
        if pixel_groups_by_variant is None or preprocessing not in pixel_groups_by_variant:
            raise ValueError(f"No pixel variability sample supplied for {preprocessing}.")
        patient_groups = pixel_groups_by_variant[preprocessing]
        all_positions = np.concatenate([train_positions, valid_positions])
        spreads = np.asarray([
            _patient_pc_spread(pca, patient_groups[int(position)])
            for position in all_positions
        ])
        train_spread = spreads[: len(train_positions)]
        valid_spread = spreads[len(train_positions) :]
        median_spread = max(float(np.median(train_spread)), 1e-12)
        train_relative = np.clip(np.sqrt(np.maximum(train_spread, 1e-12) / median_spread), 0.5, 2.0)
        valid_relative = np.clip(np.sqrt(np.maximum(valid_spread, 1e-12) / median_spread), 0.5, 2.0)
        train_relative_mean = float(train_relative.mean())
        train_relative /= train_relative_mean
        valid_relative /= train_relative_mean
        noise = max(float(gp.kernel_.k2.noise_level), 1e-5)
        hetero_gp = GaussianProcessRegressor(
            kernel=gp.kernel_.k1,
            alpha=noise * train_relative,
            normalize_y=GPR_CONFIG.normalize_y,
            optimizer=None,
        )
        hetero_gp, hetero_diagnostics = fit_with_convergence_diagnostics(hetero_gp, Z_train, y_train)
        mean, latent_std = hetero_gp.predict(Z_valid, return_std=True)
        y_scale = float(np.std(y_train)) or 1.0
        scale = np.sqrt(latent_std**2 + noise * valid_relative * y_scale**2)
        details = {
            "noise_variance": float(noise),
            "mean_train_relative_noise": float(np.mean(train_relative)),
            "mean_valid_relative_noise": float(np.mean(valid_relative)),
            "kernel": str(gp.kernel_),
            "log_marginal_likelihood": float(gp.log_marginal_likelihood_value_),
            **gp_diagnostics,
            "heteroscedastic_convergence_warning_count": hetero_diagnostics["convergence_warning_count"],
            "mean_function": "empirical training-target mean",
            "predictive_uncertainty": "latent variance plus held-out spread-proxy observation noise",
        }
        return {"mean": mean, "scale": scale, "distribution": "normal", "details": details}

    mean, scale = gp.predict(Z_valid, return_std=True)
    details = {
        "kernel": str(gp.kernel_),
        "log_marginal_likelihood": float(gp.log_marginal_likelihood_value_),
        **gp_diagnostics,
        "mean_function": "empirical training-target mean",
        "predictive_uncertainty": "observation-level; includes learned WhiteKernel noise",
    }
    return {"mean": mean, "scale": scale, "distribution": "normal", "details": details}


def _threshold_probability(mean: np.ndarray, scale: np.ndarray, distribution: str, df: float = 4.0):
    mean = np.asarray(mean, dtype=float)
    scale = np.maximum(np.asarray(scale, dtype=float), 1e-10)
    standardized = (0.5 - mean) / scale
    if distribution == "student_t":
        probability = student_t.sf(standardized, df=df)
    else:
        probability = norm.sf(standardized)
    return np.clip(probability, 1e-8, 1.0 - 1e-8)


def _prediction_metrics(frame: pd.DataFrame) -> dict:
    y = frame["y_true"].to_numpy(dtype=int)
    mean = frame["mean"].to_numpy(dtype=float)
    scale = np.maximum(frame["scale"].to_numpy(dtype=float), 1e-10)
    p = np.clip(frame["p_idh_wt"].to_numpy(dtype=float), 1e-8, 1 - 1e-8)
    is_student = frame["distribution"].to_numpy() == "student_t"
    log_density = np.empty(len(frame), dtype=float)
    low = np.empty(len(frame), dtype=float)
    high = np.empty(len(frame), dtype=float)
    log_density[~is_student] = norm.logpdf(y[~is_student], loc=mean[~is_student], scale=scale[~is_student])
    low[~is_student] = mean[~is_student] + norm.ppf(0.05) * scale[~is_student]
    high[~is_student] = mean[~is_student] + norm.ppf(0.95) * scale[~is_student]
    if np.any(is_student):
        standardized = (y[is_student] - mean[is_student]) / scale[is_student]
        log_density[is_student] = student_t.logpdf(standardized, df=4.0) - np.log(scale[is_student])
        quantile = student_t.ppf(0.95, df=4.0)
        low[is_student] = mean[is_student] - quantile * scale[is_student]
        high[is_student] = mean[is_student] + quantile * scale[is_student]
    return {
        "rmse": float(np.sqrt(mean_squared_error(y, mean))),
        "mae": float(mean_absolute_error(y, mean)),
        "continuous_nlpd": float(-np.mean(log_density)),
        "coverage_90": float(np.mean((y >= low) & (y <= high))),
        "width_90": float(np.mean(high - low)),
        "accuracy_at_0_5": float(accuracy_score(y, mean >= 0.5)),
        "balanced_accuracy_at_0_5": float(balanced_accuracy_score(y, mean >= 0.5)),
        "roc_auc": float(roc_auc_score(y, mean)),
        "brier_raw_threshold_probability": float(np.mean((p - y) ** 2)),
        "log_loss_raw_threshold_probability": float(log_loss(y, p, labels=[0, 1])),
    }


def run_nested_selection(
    features: dict,
    pixel_groups_by_variant: dict | None = None,
    seeds: tuple[int, ...] = (42, 101, 202),
    n_outer: int = 4,
    n_inner: int = 3,
    progress: bool = False,
) -> dict:
    """Run repeated nested patient-level CV, selecting by pooled inner RMSE."""
    patient_ids, y = _validate_patient_rows(features)
    patient_ids = patient_ids.astype(int, copy=False)
    candidates = candidate_grid(features, pixel_groups_by_variant)
    prediction_rows, selection_rows, inner_rows = [], [], []
    family_prediction_rows, family_selection_rows = [], []
    hyper_rows, robust_weight_rows = [], []

    for seed in seeds:
        for outer_fold, (outer_train, outer_valid) in enumerate(
            _patient_stratified_splits(patient_ids, y, n_splits=n_outer, seed=int(seed)),
            start=1,
        ):
            if progress:
                print(
                    f"Nested selection seed={seed}, outer fold={outer_fold}/{n_outer}: "
                    f"scoring {len(candidates)} candidates",
                    flush=True,
                )
            scored_candidates = []
            for candidate in candidates:
                inner_predictions = np.full(len(outer_train), np.nan, dtype=float)
                failures = []
                fit_diagnostics = []
                for inner_fold, (inner_train_rel, inner_valid_rel) in enumerate(
                    _patient_stratified_splits(
                        patient_ids[outer_train],
                        y[outer_train],
                        n_splits=n_inner,
                        seed=int(seed * 100 + outer_fold),
                    ),
                    start=1,
                ):
                    inner_train = outer_train[inner_train_rel]
                    inner_valid = outer_train[inner_valid_rel]
                    try:
                        fit = _fit_predict_fold(
                            features,
                            candidate,
                            inner_train,
                            inner_valid,
                            seed=int(seed * 10000 + outer_fold * 100 + inner_fold),
                            pixel_groups_by_variant=pixel_groups_by_variant,
                        )
                        inner_predictions[inner_valid_rel] = fit["mean"]
                        fit_diagnostics.append(fit["details"])
                    except Exception as error:
                        failures.append(f"inner fold {inner_fold}: {type(error).__name__}: {error}")
                if failures or np.isnan(inner_predictions).any():
                    score = float("inf")
                    error_message = " | ".join(failures)
                else:
                    score = float(np.sqrt(mean_squared_error(y[outer_train], inner_predictions)))
                    error_message = ""
                row = {
                    "seed": int(seed),
                    "outer_fold": int(outer_fold),
                    **candidate,
                    "family": candidate_family(candidate),
                    "inner_rmse": score,
                    "error": error_message,
                    "convergence_warning_count": int(sum(
                        item.get("convergence_warning_count", 0) for item in fit_diagnostics
                    )),
                    "heteroscedastic_convergence_warning_count": int(sum(
                        item.get("heteroscedastic_convergence_warning_count", 0)
                        for item in fit_diagnostics
                    )),
                    "optimizer_failed_fits": int(sum(
                        not item.get("optimizer_success", True) for item in fit_diagnostics
                    )),
                    "convergence_warning_messages": " | ".join(
                        item.get("convergence_warning_messages", "")
                        for item in fit_diagnostics
                        if item.get("convergence_warning_messages")
                    ),
                }
                inner_rows.append(row)
                scored_candidates.append((score, candidate))
                if progress and len(scored_candidates) % 8 == 0:
                    print(
                        f"  completed {len(scored_candidates)}/{len(candidates)} candidates",
                        flush=True,
                    )

            finite = [item for item in scored_candidates if np.isfinite(item[0])]
            if not finite:
                raise RuntimeError(f"Every candidate failed in outer split seed={seed}, fold={outer_fold}.")
            best_score, best_candidate = min(finite, key=lambda item: item[0])
            outer_fit = _fit_predict_fold(
                features,
                best_candidate,
                outer_train,
                outer_valid,
                seed=int(seed * 10000 + outer_fold),
                pixel_groups_by_variant=pixel_groups_by_variant,
                include_details=True,
            )
            probabilities = _threshold_probability(
                outer_fit["mean"],
                outer_fit["scale"],
                outer_fit["distribution"],
                df=outer_fit.get("df", 4.0),
            )
            for local_index, position in enumerate(outer_valid):
                prediction_rows.append({
                    "seed": int(seed),
                    "outer_fold": int(outer_fold),
                    "patient_id": int(patient_ids[position]),
                    "y_true": int(y[position]),
                    "preprocessing": best_candidate["preprocessing"],
                    "model_id": best_candidate["model_id"],
                    "model": best_candidate["model"],
                    "representation": best_candidate["representation"],
                    "distribution": outer_fit["distribution"],
                    "mean": float(outer_fit["mean"][local_index]),
                    "scale": float(outer_fit["scale"][local_index]),
                    "p_idh_wt": float(probabilities[local_index]),
                    "inner_rmse": float(best_score),
                })
            selection_rows.append({
                "seed": int(seed),
                "outer_fold": int(outer_fold),
                "n_outer_train": int(len(outer_train)),
                "n_outer_test": int(len(outer_valid)),
                "selected_inner_rmse": float(best_score),
                **best_candidate,
            })
            hyper_rows.append({
                "seed": int(seed),
                "outer_fold": int(outer_fold),
                "family": "full_joint_selection",
                "preprocessing": best_candidate["preprocessing"],
                "model_id": best_candidate["model_id"],
                **{key: value for key, value in outer_fit["details"].items() if np.isscalar(value)},
            })
            if best_candidate["likelihood"] == "student_t":
                for position, weight in zip(outer_train, outer_fit["details"]["robust_weights"]):
                    robust_weight_rows.append({
                        "seed": int(seed),
                        "outer_fold": int(outer_fold),
                        "patient_id": int(patient_ids[position]),
                        "robust_weight": float(weight),
                        "family": "full_joint_selection",
                    })

            # Each family gets its own inner selection and outer evaluation.
            # This permits paired comparisons of model families without using
            # the outer labels to choose their preprocessing/configuration.
            families = sorted({candidate_family(candidate) for _, candidate in finite})
            for family in families:
                family_pool = [
                    (score, candidate)
                    for score, candidate in finite
                    if candidate_family(candidate) == family
                ]
                family_score, family_candidate = min(family_pool, key=lambda item: item[0])
                if family_candidate["candidate_id"] == best_candidate["candidate_id"]:
                    family_fit = outer_fit
                else:
                    family_fit = _fit_predict_fold(
                        features,
                        family_candidate,
                        outer_train,
                        outer_valid,
                        seed=int(seed * 10000 + outer_fold + 5000),
                        pixel_groups_by_variant=pixel_groups_by_variant,
                        include_details=True,
                    )
                family_probabilities = _threshold_probability(
                    family_fit["mean"],
                    family_fit["scale"],
                    family_fit["distribution"],
                    df=family_fit.get("df", 4.0),
                )
                for local_index, position in enumerate(outer_valid):
                    family_prediction_rows.append({
                        "seed": int(seed),
                        "outer_fold": int(outer_fold),
                        "family": family,
                        "patient_id": int(patient_ids[position]),
                        "y_true": int(y[position]),
                        "preprocessing": family_candidate["preprocessing"],
                        "model_id": family_candidate["model_id"],
                        "model": family_candidate["model"],
                        "distribution": family_fit["distribution"],
                        "mean": float(family_fit["mean"][local_index]),
                        "scale": float(family_fit["scale"][local_index]),
                        "p_idh_wt": float(family_probabilities[local_index]),
                        "inner_rmse": float(family_score),
                    })
                family_selection_rows.append({
                    "seed": int(seed),
                    "outer_fold": int(outer_fold),
                    "family": family,
                    "selected_inner_rmse": float(family_score),
                    **family_candidate,
                })
                family_hyper = {
                    "seed": int(seed),
                    "outer_fold": int(outer_fold),
                    "family": family,
                    "preprocessing": family_candidate["preprocessing"],
                    "model_id": family_candidate["model_id"],
                    **{key: value for key, value in family_fit["details"].items() if np.isscalar(value)},
                }
                hyper_rows.append(family_hyper)
                if family_candidate["likelihood"] == "student_t":
                    for position, weight in zip(outer_train, family_fit["details"]["robust_weights"]):
                        robust_weight_rows.append({
                            "seed": int(seed),
                            "outer_fold": int(outer_fold),
                            "patient_id": int(patient_ids[position]),
                            "robust_weight": float(weight),
                            "family": family,
                        })

    predictions = pd.DataFrame(prediction_rows)
    selections = pd.DataFrame(selection_rows)
    family_predictions = pd.DataFrame(family_prediction_rows)
    family_selections = pd.DataFrame(family_selection_rows)
    inner_scores = pd.DataFrame(inner_rows)
    hyperparameters = pd.DataFrame(hyper_rows)
    robust_weights = pd.DataFrame(robust_weight_rows)

    per_seed_rows = []
    for seed, group in predictions.groupby("seed"):
        per_seed_rows.append({"seed": int(seed), **_prediction_metrics(group)})
    per_seed = pd.DataFrame(per_seed_rows)
    score_columns = [column for column in per_seed.columns if column != "seed"]
    summary = pd.DataFrame([{
        "metric": metric,
        "mean_across_seeds": float(per_seed[metric].mean()),
        "sd_across_seeds": float(per_seed[metric].std(ddof=1)),
    } for metric in score_columns])
    family_metric_rows = []
    for (family, seed), group in family_predictions.groupby(["family", "seed"]):
        family_metric_rows.append({"family": family, "seed": int(seed), **_prediction_metrics(group)})
    family_per_seed = pd.DataFrame(family_metric_rows)
    family_summary_rows = []
    for family, group in family_per_seed.groupby("family"):
        for metric in score_columns:
            family_summary_rows.append({
                "family": family,
                "metric": metric,
                "mean_across_seeds": float(group[metric].mean()),
                "sd_across_seeds": float(group[metric].std(ddof=1)),
            })
    family_summary = pd.DataFrame(family_summary_rows)
    selection_frequency = (
        selections.groupby(["preprocessing", "model_id", "model"], as_index=False)
        .size()
        .rename(columns={"size": "outer_selection_count"})
        .sort_values("outer_selection_count", ascending=False)
    )
    family_selection_frequency = (
        family_selections.groupby(["family", "preprocessing", "model_id", "model"], as_index=False)
        .size()
        .rename(columns={"size": "outer_selection_count"})
        .sort_values(["family", "outer_selection_count"], ascending=[True, False])
    )
    patient_predictions = (
        predictions.groupby(["patient_id", "y_true"], as_index=False)
        .agg(
            mean_predicted_score=("mean", "mean"),
            mean_predictive_scale=("scale", "mean"),
            mean_p_idh_wt=("p_idh_wt", "mean"),
            n_repeated_outer_predictions=("seed", "size"),
        )
    )
    return {
        "predictions": predictions,
        "selections": selections,
        "family_predictions": family_predictions,
        "family_selections": family_selections,
        "inner_scores": inner_scores,
        "hyperparameters": hyperparameters,
        "robust_weights": robust_weights,
        "per_seed_metrics": per_seed,
        "summary": summary,
        "family_per_seed_metrics": family_per_seed,
        "family_summary": family_summary,
        "selection_frequency": selection_frequency,
        "family_selection_frequency": family_selection_frequency,
        "patient_predictions": patient_predictions,
        "candidates": pd.DataFrame(candidates),
        "n_outer": n_outer,
        "n_inner": n_inner,
    }


def calibration_bins(patient_predictions: pd.DataFrame, n_bins: int = 5) -> pd.DataFrame:
    """Equal-count calibration bins using one averaged OOF score per patient."""
    frame = patient_predictions[["y_true", "mean_p_idh_wt"]].copy()
    frame["bin"] = pd.qcut(frame["mean_p_idh_wt"], q=n_bins, duplicates="drop")
    return (
        frame.groupby("bin", observed=True)
        .agg(
            n_patients=("y_true", "size"),
            mean_predicted_probability=("mean_p_idh_wt", "mean"),
            observed_idh_wt_fraction=("y_true", "mean"),
        )
        .reset_index()
    )


def bootstrap_patient_oof_intervals(
    predictions: pd.DataFrame,
    *,
    n_bootstrap: int = 2000,
    seed: int = 2026,
) -> pd.DataFrame:
    """Bootstrap patients around repeated nested OOF metrics.

    One class-stratified patient resample is reused across split seeds, keeping
    repeated predictions for a patient together. The intervals are conditional
    on the fitted outer-fold models and observed split seeds; they do not
    include the variation from refitting the complete nested procedure.
    """
    required = {"seed", "patient_id", "y_true", "mean", "p_idh_wt"}
    missing = required - set(predictions.columns)
    if missing:
        raise ValueError(f"Predictions are missing required columns: {sorted(missing)}")
    if n_bootstrap < 100:
        raise ValueError("Use at least 100 bootstrap replicates for percentile intervals.")
    frames = {}
    patient_ids = None
    labels = None
    for split_seed, group in predictions.groupby("seed", sort=True):
        if group["patient_id"].duplicated().any():
            raise ValueError(f"Seed {split_seed} has multiple OOF rows for a patient.")
        group = group.set_index("patient_id").sort_index()
        current_ids = group.index.to_numpy()
        current_labels = group["y_true"].to_numpy(dtype=int)
        if patient_ids is None:
            patient_ids = current_ids
            labels = current_labels
        elif not np.array_equal(current_ids, patient_ids) or not np.array_equal(current_labels, labels):
            raise ValueError("Every split seed must contain the same patients and labels.")
        frames[int(split_seed)] = group

    class0 = patient_ids[labels == 0]
    class1 = patient_ids[labels == 1]
    if not len(class0) or not len(class1):
        raise ValueError("Both classes are required for patient-stratified bootstrap.")

    def calculate(sampled_ids: np.ndarray) -> dict[str, float]:
        per_seed = []
        for group in frames.values():
            sampled = group.loc[sampled_ids]
            y = sampled["y_true"].to_numpy(dtype=int)
            mean = sampled["mean"].to_numpy(dtype=float)
            probability = sampled["p_idh_wt"].to_numpy(dtype=float)
            per_seed.append({
                "roc_auc": float(roc_auc_score(y, mean)),
                "rmse": float(np.sqrt(mean_squared_error(y, mean))),
                "balanced_accuracy_at_0_5": float(balanced_accuracy_score(y, mean >= 0.5)),
                "accuracy_at_0_5": float(accuracy_score(y, mean >= 0.5)),
                "brier_raw_threshold_probability": float(np.mean((probability - y) ** 2)),
            })
        return {metric: float(np.mean([row[metric] for row in per_seed])) for metric in per_seed[0]}

    point = calculate(patient_ids)
    rng = np.random.default_rng(seed)
    bootstrap_values = {metric: [] for metric in point}
    for _ in range(n_bootstrap):
        sampled_ids = np.concatenate((
            rng.choice(class0, size=len(class0), replace=True),
            rng.choice(class1, size=len(class1), replace=True),
        ))
        result = calculate(sampled_ids)
        for metric, value in result.items():
            bootstrap_values[metric].append(value)
    return pd.DataFrame([
        {
            "metric": metric,
            "estimate_mean_across_seeds": value,
            "patient_bootstrap_2_5_percentile": float(np.percentile(bootstrap_values[metric], 2.5)),
            "patient_bootstrap_97_5_percentile": float(np.percentile(bootstrap_values[metric], 97.5)),
            "n_bootstrap": int(n_bootstrap),
            "scope": "conditional on fitted outer-fold models and observed split seeds",
        }
        for metric, value in point.items()
    ])


def paired_family_bootstrap_differences(
    predictions: pd.DataFrame,
    *,
    group_column: str = "family",
    n_bootstrap: int = 2000,
    seed: int = 2027,
) -> pd.DataFrame:
    """Paired patient-bootstrap differences for nested outer-fold families.

    The same stratified patient resample is applied to both models and every
    split seed. Differences are reported as model A minus model B. Intervals
    are conditional on the fitted outer-fold predictions and are descriptive;
    no multiple-comparison adjustment is applied.
    """
    required = {"seed", group_column, "patient_id", "y_true", "mean"}
    missing = required - set(predictions.columns)
    if missing:
        raise ValueError(f"Predictions are missing required columns: {sorted(missing)}")
    if n_bootstrap < 100:
        raise ValueError("Use at least 100 paired bootstrap replicates.")

    families = sorted(predictions[group_column].dropna().unique())
    split_seeds = sorted(predictions["seed"].unique())
    indexed: dict[tuple[int, str], pd.DataFrame] = {}
    common_ids = None
    common_labels = None
    for split_seed in split_seeds:
        for family in families:
            subset = predictions.loc[
                (predictions["seed"] == split_seed) & (predictions[group_column] == family)
            ].copy()
            if subset["patient_id"].duplicated().any():
                raise ValueError(f"{family}, seed {split_seed} has duplicate patient predictions.")
            subset = subset.set_index("patient_id").sort_index()
            ids = subset.index.to_numpy()
            labels = subset["y_true"].to_numpy(dtype=int)
            if common_ids is None:
                common_ids, common_labels = ids, labels
            elif not np.array_equal(ids, common_ids) or not np.array_equal(labels, common_labels):
                raise ValueError("Every model family and split seed must have matching patient OOF rows.")
            indexed[(int(split_seed), str(family))] = subset

    class0 = common_ids[common_labels == 0]
    class1 = common_ids[common_labels == 1]
    rng = np.random.default_rng(seed)
    rows = []
    metric_names = ("roc_auc", "rmse", "balanced_accuracy_at_0_5")

    def calculate(group_a: str, group_b: str, sampled_ids: np.ndarray) -> dict[str, float]:
        differences = {metric: [] for metric in metric_names}
        for split_seed in split_seeds:
            a = indexed[(int(split_seed), group_a)].loc[sampled_ids]
            b = indexed[(int(split_seed), group_b)].loc[sampled_ids]
            y = a["y_true"].to_numpy(dtype=int)
            mean_a = a["mean"].to_numpy(dtype=float)
            mean_b = b["mean"].to_numpy(dtype=float)
            metric_a = {
                "roc_auc": roc_auc_score(y, mean_a),
                "rmse": np.sqrt(mean_squared_error(y, mean_a)),
                "balanced_accuracy_at_0_5": balanced_accuracy_score(y, mean_a >= 0.5),
            }
            metric_b = {
                "roc_auc": roc_auc_score(y, mean_b),
                "rmse": np.sqrt(mean_squared_error(y, mean_b)),
                "balanced_accuracy_at_0_5": balanced_accuracy_score(y, mean_b >= 0.5),
            }
            for metric in metric_names:
                differences[metric].append(float(metric_a[metric] - metric_b[metric]))
        return {metric: float(np.mean(values)) for metric, values in differences.items()}

    for group_a, group_b in combinations(families, 2):
        point = calculate(group_a, group_b, common_ids)
        draws = {metric: [] for metric in metric_names}
        for _ in range(n_bootstrap):
            sampled_ids = np.concatenate((
                rng.choice(class0, size=len(class0), replace=True),
                rng.choice(class1, size=len(class1), replace=True),
            ))
            sample_result = calculate(group_a, group_b, sampled_ids)
            for metric, value in sample_result.items():
                draws[metric].append(value)
        for metric in metric_names:
            values = np.asarray(draws[metric])
            rows.append({
                "model_a": group_a,
                "model_b": group_b,
                "metric": metric,
                "difference_a_minus_b_mean_across_seeds": point[metric],
                "paired_patient_bootstrap_2_5_percentile": float(np.percentile(values, 2.5)),
                "paired_patient_bootstrap_97_5_percentile": float(np.percentile(values, 97.5)),
                "bootstrap_probability_difference_positive": float(np.mean(values > 0)),
                "n_bootstrap": int(n_bootstrap),
                "scope": "paired and conditional on fitted outer-fold models; unadjusted exploratory comparisons",
            })
    return pd.DataFrame(rows)


def patient_oof_residual_diagnostics(predictions: pd.DataFrame) -> pd.DataFrame:
    """Summarize nested OOF residuals by observed class and predicted-score quartile."""
    required = {"seed", "patient_id", "y_true", "mean", "scale", "distribution"}
    missing = required - set(predictions.columns)
    if missing:
        raise ValueError(f"Predictions are missing required columns: {sorted(missing)}")
    rows = []
    for split_seed, values in predictions.groupby("seed", sort=True):
        frame = values.copy()
        if frame["patient_id"].duplicated().any():
            raise ValueError(f"Seed {split_seed} contains repeated patient OOF predictions.")
        frame["residual"] = frame["y_true"].to_numpy(dtype=float) - frame["mean"].to_numpy(dtype=float)
        scale = np.maximum(frame["scale"].to_numpy(dtype=float), 1e-10)
        student = frame["distribution"].to_numpy() == "student_t"
        multiplier = np.full(len(frame), norm.ppf(0.95), dtype=float)
        multiplier[student] = student_t.ppf(0.95, df=4.0)
        frame["covered_90"] = np.abs(frame["residual"].to_numpy()) <= multiplier * scale
        frame["score_quartile"] = pd.qcut(
            frame["mean"], q=4, labels=False, duplicates="drop"
        )
        for group_type, group_column in (("observed_class", "y_true"), ("predicted_score_quartile", "score_quartile")):
            for label, group in frame.groupby(group_column, observed=True):
                residual = group["residual"].to_numpy(dtype=float)
                rows.append({
                    "seed": int(split_seed),
                    "group_type": group_type,
                    "group": str(label),
                    "n_patients": int(len(group)),
                    "mean_residual_y_minus_prediction": float(np.mean(residual)),
                    "mean_absolute_residual": float(np.mean(np.abs(residual))),
                    "rmse": float(np.sqrt(np.mean(residual**2))),
                    "coverage_90": float(group["covered_90"].mean()),
                })
    return pd.DataFrame(rows)


def bag_error_by_entry_count(features: dict, predictions: pd.DataFrame) -> pd.DataFrame:
    """Summarize nested OOF errors by the number of entries for each patient."""
    entry_counts = np.asarray([len(bag) for bag in features["entry_bags_by_variant"]["APOLLO current"]])
    counts = pd.DataFrame({"patient_id": features["patient_ids"], "entry_count": entry_counts})
    averaged = predictions.groupby("patient_id", as_index=False).agg(
        y_true=("y_true", "first"),
        mean_predicted_score=("mean", "mean"),
        mean_p_idh_wt=("p_idh_wt", "mean"),
    )
    averaged["absolute_regression_error"] = np.abs(averaged["mean_predicted_score"] - averaged["y_true"])
    averaged["brier_component"] = (averaged["mean_p_idh_wt"] - averaged["y_true"]) ** 2
    return averaged.merge(counts, on="patient_id").groupby("entry_count", as_index=False).agg(
        n_patients=("patient_id", "size"),
        mean_absolute_regression_error=("absolute_regression_error", "mean"),
        mean_brier_component=("brier_component", "mean"),
    )

