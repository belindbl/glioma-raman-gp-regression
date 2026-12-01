"""Head-to-head GPR vs. Laplace GPC + biochemical kernel benchmark on APOLLO spectra.

Uses the published Lita et al. (APOLLO) per-spectrum preprocessed dataset
(`data/preprocessed.npy`) as the fixed upstream baseline, aggregates pixel-weighted
patient means (46 unique patients), and evaluates GPR baselines vs. Laplace GPC
across kernel families (RBF, Matern-5/2, Matern-3/2, RationalQuadratic, 2-region
additive, and 6-block wavenumber-mapped biochemical additive) under strict
patient-grouped nested CV.

Saves all outputs to `data/gpc_biochemical_results/` without touching existing
thesis result CSVs.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from glioma_raman_gp_regression.gpc_biochemical import (
    GPC_BENCHMARK_MODELS,
    GPC_CONFIG,
    run_gpc_nested_benchmark,
)
from glioma_raman_gp_regression.raw_preprocessing import PROCESSED_CHANNELS


def load_apollo_patient_means(preprocessed_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, pd.DataFrame]:
    """Load pixel-weighted patient mean spectra from `data/preprocessed.npy`."""
    entries = np.load(preprocessed_path, allow_pickle=True)
    sums: dict[int, np.ndarray] = {}
    counts: dict[int, int] = {}
    targets: dict[int, int] = {}
    subclasses: dict[int, int] = {}

    for item in entries:
        pid = int(item["patient_id"])
        cid = int(item["class_id"])
        y_bin = int(cid >= 4)  # 0 = IDHmut (LGm-1..3), 1 = IDHwt (LGm-4..6)
        data = np.asarray(item["data"], dtype=np.float64).reshape(-1, PROCESSED_CHANNELS)
        if pid not in sums:
            sums[pid] = np.zeros(PROCESSED_CHANNELS, dtype=np.float64)
            counts[pid] = 0
            targets[pid] = y_bin
            subclasses[pid] = cid
        else:
            if targets[pid] != y_bin:
                raise ValueError(f"Conflicting IDH label for patient {pid}.")
        sums[pid] += data.sum(axis=0)
        counts[pid] += len(data)

    patient_ids = np.array(sorted(sums.keys()), dtype=int)
    X = np.vstack([sums[pid] / counts[pid] for pid in patient_ids])
    y = np.array([targets[pid] for pid in patient_ids], dtype=int)
    meta = pd.DataFrame({
        "patient_id": patient_ids,
        "y_idh_wt": y,
        "lgm_class_id": [subclasses[pid] for pid in patient_ids],
        "n_pixels": [counts[pid] for pid in patient_ids],
    })
    return patient_ids, X, y, meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Run APOLLO GPR vs. biochemical GPC benchmark.")
    parser.add_argument(
        "--data",
        type=Path,
        default=REPO_ROOT / "data" / "preprocessed.npy",
        help="Path to APOLLO preprocessed.npy",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "data" / "gpc_biochemical_results",
        help="Directory to write CSV outputs",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=[42, 101, 202],
        help="Repeated patient-level CV seeds",
    )
    parser.add_argument("--outer-splits", type=int, default=4)
    parser.add_argument("--inner-splits", type=int, default=3)
    args = parser.parse_args()

    patient_ids, X, y, meta = load_apollo_patient_means(args.data)
    print(f"Loaded {len(patient_ids)} unique patients ({int((y == 0).sum())} IDHmut, {int((y == 1).sum())} IDHwt), {X.shape[1]} channels.")
    print("LGm subclass patient counts:", meta["lgm_class_id"].value_counts().sort_index().to_dict())

    results = run_gpc_nested_benchmark(
        patient_ids=patient_ids,
        X=X,
        y=y,
        models=GPC_BENCHMARK_MODELS,
        seeds=tuple(args.seeds),
        n_outer_splits=args.outer_splits,
        n_inner_splits=args.inner_splits,
        include_nested_selector=True,
        config=GPC_CONFIG,
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for key, df in results.items():
        df.to_csv(args.out_dir / f"gpc_biochemical_{key}.csv", index=False)

    summary = results["summary"].sort_values("log_loss_mean", ascending=True)
    display_cols = [
        "model_id",
        "roc_auc_mean",
        "balanced_accuracy_mean",
        "log_loss_mean",
        "brier_mean",
        "adaptive_ece_mean",
        "bal_acc_at_80pct_cov_total_ent_mean",
        "total_bound_hits_mean",
    ]
    print("\n=== Head-to-Head Summary (Sorted by Log-Loss / NLL, lower is better) ===")
    print(summary[display_cols].to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    bw = results["biochem_weights"]
    m52_bw = bw[bw["model_id"] == "gpc_biochem6_matern52"]
    if len(m52_bw):
        bw_summary = (
            m52_bw.groupby(["block", "label", "wn_start", "wn_end"], sort=False)[
                ["amplitude_fraction", "length_scale"]
            ]
            .agg(["mean", "std"])
            .reset_index()
        )
        print("\n=== Learned 6-Block Biochemical Weights (GPC Matern-5/2) ===")
        print(bw_summary.to_string(index=False))

    sel = results["nested_selections"]
    if len(sel):
        print("\n=== Inner-CV NLL Nested Selector Frequency ===")
        print(sel["selected_model_id"].value_counts().to_string())

    print(f"\nSaved outputs to: {args.out_dir}")


if __name__ == "__main__":
    main()
