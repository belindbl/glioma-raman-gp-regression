"""Immutable model settings shared by the exploratory validation modules."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class GPRSettings:
    alpha_jitter: float = 1e-6
    normalize_y: bool = True
    n_restarts_optimizer: int = 1
    n_restarts_stability: int = 2
    signal_variance_initial: float = 1.0
    signal_variance_bounds: tuple[float, float] = (1e-3, 1e3)
    rbf_length_scale_initial: float = 1.0
    rbf_length_scale_bounds: tuple[float, float] = (1e-2, 1e2)
    white_noise_initial: float = 0.1
    white_noise_bounds: tuple[float, float] = (1e-5, 1e2)


@dataclass(frozen=True)
class BagKernelSettings:
    length_scale_starts: tuple[float, ...] = (0.5, 1.5)
    amplitude_variance_bounds: tuple[float, float] = (1e-3, 1e3)
    length_scale_bounds: tuple[float, float] = (0.1, 10.0)
    noise_variance_bounds: tuple[float, float] = (1e-5, 1e2)
    optimizer: str = "L-BFGS-B"


@dataclass(frozen=True)
class AdditiveKernelSettings:
    amplitude_initial: float = 0.5
    amplitude_bounds: tuple[float, float] = (1e-3, 1e3)
    length_scale_initial: float = 1.0
    length_scale_bounds: tuple[float, float] = (0.03, 30.0)
    noise_variance_initial: float = 0.1
    noise_variance_bounds: tuple[float, float] = (1e-5, 1e2)
    optimizer: str = "L-BFGS-B"


@dataclass(frozen=True)
class DBSCANSettings:
    eps: float = 0.28
    min_samples: int = 5
    reference_spectra_per_patient: int = 256


GPR_CONFIG = GPRSettings()
BAG_KERNEL_CONFIG = BagKernelSettings()
ADDITIVE_KERNEL_CONFIG = AdditiveKernelSettings()
DBSCAN_CONFIG = DBSCANSettings()
