"""Approximate wavenumber axis and biochemical spectral blocks for APOLLO Raman spectra.

Based on the APOLLO paper (Lita et al.), the 1,738 raw spectrometer channels span
50--3399 cm^-1, and preprocessing removes 0--248.65 cm^-1 and the biological silent
region 1797--2698 cm^-1, yielding 1,167 retained channels via the two disjoint
slices ((104, 907), (1374, 1738)).

Note: np.linspace(50.0, 3399.0, 1738) is a uniform-grid approximation to the
spectrometer dispersion axis (index 103 = 248.59 cm^-1, index 906 = 1796.80 cm^-1,
index 1373 = 2697.19 cm^-1, index 1374 = 2699.12 cm^-1, agreeing with the reported
cutoffs to <1 cm^-1).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .raw_preprocessing import (
    APOLLO_RETAINED_SLICES,
    PROCESSED_CHANNELS,
    RAW_CHANNELS,
)

APOLLO_WAVENUMBER_START = 50.0
APOLLO_WAVENUMBER_END = 3399.0

# Split cutpoints (in cm^-1) within each retained slice to partition all 1,167 channels
# contiguously without gaps or overlaps.
FINGERPRINT_CUTPOINTS_CM1 = (600.0, 985.0, 1380.0)
HIGH_WAVENUMBER_CUTPOINTS_CM1 = (3080.0,)


@dataclass(frozen=True)
class SpectralRegion:
    """Contiguous slice of the 1,167-channel APOLLO preprocessed spectrum."""

    name: str
    label: str
    start_idx: int
    stop_idx: int
    wn_start: float
    wn_end: float
    biochemical_note: str

    @property
    def n_channels(self) -> int:
        return self.stop_idx - self.start_idx

    @property
    def indices(self) -> slice:
        return slice(self.start_idx, self.stop_idx)


def apollo_raw_wavenumbers() -> np.ndarray:
    """Approximate uniform wavenumber axis (cm^-1) for the 1,738 raw APOLLO channels."""
    return np.linspace(APOLLO_WAVENUMBER_START, APOLLO_WAVENUMBER_END, RAW_CHANNELS, dtype=np.float64)


def apollo_processed_wavenumbers() -> np.ndarray:
    """Approximate wavenumber axis (cm^-1) for the 1,167 retained APOLLO channels."""
    raw_wn = apollo_raw_wavenumbers()
    segments = [raw_wn[start:stop] for start, stop in APOLLO_RETAINED_SLICES]
    wavenumbers = np.concatenate(segments)
    if wavenumbers.shape != (PROCESSED_CHANNELS,):
        raise AssertionError(
            f"Expected {PROCESSED_CHANNELS} processed wavenumbers, got {wavenumbers.shape}."
        )
    return wavenumbers


def validate_region_partition(
    regions: tuple[SpectralRegion, ...],
    n_channels: int = PROCESSED_CHANNELS,
    *,
    require_full_coverage: bool = True,
) -> None:
    """Assert that regions are valid, ordered, non-overlapping slices within [0, n_channels).

    When `require_full_coverage=True` (default), also asserts an exact contiguous
    partition covering every channel from 0 to n_channels without gaps.
    """
    if not regions:
        raise ValueError("Region partition must not be empty.")
    cursor = 0
    for region in regions:
        if region.start_idx < 0 or region.stop_idx > n_channels:
            raise ValueError(
                f"Region {region.name!r} bounds [{region.start_idx}, {region.stop_idx}) outside [0, {n_channels})."
            )
        if region.stop_idx <= region.start_idx:
            raise ValueError(f"Region {region.name!r} has non-positive width.")
        if require_full_coverage:
            if region.start_idx != cursor:
                raise ValueError(
                    f"Non-contiguous partition at {region.name!r}: expected start {cursor}, got {region.start_idx}."
                )
        else:
            if region.start_idx < cursor:
                raise ValueError(
                    f"Overlapping or unsorted region {region.name!r}: start {region.start_idx} < previous stop {cursor}."
                )
        cursor = region.stop_idx
    if require_full_coverage and cursor != n_channels:
        raise ValueError(f"Partition ends at {cursor}, expected {n_channels}.")


def two_region_blocks() -> tuple[SpectralRegion, ...]:
    """Return the two physically disjoint APOLLO spectral regions (fingerprint + high-wavenumber)."""
    wn = apollo_processed_wavenumbers()
    split_idx = APOLLO_RETAINED_SLICES[0][1] - APOLLO_RETAINED_SLICES[0][0]
    regions = (
        SpectralRegion(
            name="fingerprint",
            label="Fingerprint (249-1797 cm^-1)",
            start_idx=0,
            stop_idx=split_idx,
            wn_start=float(wn[0]),
            wn_end=float(wn[split_idx - 1]),
            biochemical_note="Low-wavenumber + biochemical fingerprint (nucleic acids, proteins, lipids, heme).",
        ),
        SpectralRegion(
            name="high_wavenumber",
            label="High-wavenumber (2698-3399 cm^-1)",
            start_idx=split_idx,
            stop_idx=PROCESSED_CHANNELS,
            wn_start=float(wn[split_idx]),
            wn_end=float(wn[-1]),
            biochemical_note="CH2/CH3 lipid-protein stretching (2800-3050 cm^-1) and water OH band (3100-3400 cm^-1).",
        ),
    )
    validate_region_partition(regions)
    return regions


def biochemical_blocks() -> tuple[SpectralRegion, ...]:
    """Return 6 contiguous biochemical Raman blocks partitioning all 1,167 APOLLO channels."""
    wn = apollo_processed_wavenumbers()
    fp_end = APOLLO_RETAINED_SLICES[0][1] - APOLLO_RETAINED_SLICES[0][0]

    fp_wn = wn[:fp_end]
    hw_wn = wn[fp_end:]

    fp_cuts = [0] + [int(np.searchsorted(fp_wn, cut, side="left")) for cut in FINGERPRINT_CUTPOINTS_CM1] + [fp_end]
    hw_cuts = [fp_end] + [fp_end + int(np.searchsorted(hw_wn, cut, side="left")) for cut in HIGH_WAVENUMBER_CUTPOINTS_CM1] + [PROCESSED_CHANNELS]

    specs = (
        (
            "low_wavenumber",
            "Low-wavenumber (250-600 cm^-1)",
            fp_cuts[0],
            fp_cuts[1],
            "Skeletal deformations, disulfide/glass substrate edge.",
        ),
        (
            "nucleic_carb",
            "Nucleic acids / 2-HG / calcification (600-985 cm^-1)",
            fp_cuts[1],
            fp_cuts[2],
            "DNA/RNA ring breathing (785 cm^-1), proline/tyrosine (830-855), 2-HG/calcification (860-960 cm^-1).",
        ),
        (
            "aromatic_backbone",
            "Aromatic / phospholipid / Amide III (985-1380 cm^-1)",
            fp_cuts[2],
            fp_cuts[3],
            "Phenylalanine (1003 cm^-1), lipid/phosphate backbone (1060-1130), Amide III (1240-1300), nucleic acids (1335).",
        ),
        (
            "lipid_protein_amide",
            "Lipid-protein CH2/CH3 & Amide I (1380-1800 cm^-1)",
            fp_cuts[3],
            fp_cuts[4],
            "CH2/CH3 lipid-protein bending (1440-1450 cm^-1), heme/carotenoids (1520-1585), Amide I/C=C (1655-1660).",
        ),
        (
            "ch_stretch",
            "High-wavenumber CH stretching (2700-3080 cm^-1)",
            hw_cuts[0],
            hw_cuts[1],
            "Symmetric/asymmetric CH2/CH3 lipid vs. protein stretching (2850, 2885, 2935 cm^-1).",
        ),
        (
            "oh_water",
            "Water OH stretching (3080-3400 cm^-1)",
            hw_cuts[1],
            hw_cuts[2],
            "Broad tissue water OH-stretching envelope (3100-3400 cm^-1).",
        ),
    )

    regions = tuple(
        SpectralRegion(
            name=name,
            label=label,
            start_idx=start,
            stop_idx=stop,
            wn_start=float(wn[start]),
            wn_end=float(wn[stop - 1]),
            biochemical_note=note,
        )
        for name, label, start, stop, note in specs
    )
    validate_region_partition(regions)
    return regions


def core_biochemical_blocks() -> tuple[SpectralRegion, ...]:
    """Return the 4 core biochemical blocks (600-1800 and 2700-3080 cm^-1), excluding edge bands."""
    core_names = {"nucleic_carb", "aromatic_backbone", "lipid_protein_amide", "ch_stretch"}
    regions = tuple(r for r in biochemical_blocks() if r.name in core_names)
    validate_region_partition(regions, require_full_coverage=False)
    return regions


def core_fingerprint_blocks() -> tuple[SpectralRegion, ...]:
    """Return the 3 core fingerprint biochemical blocks (600-1800 cm^-1) only."""
    fp_names = {"nucleic_carb", "aromatic_backbone", "lipid_protein_amide"}
    regions = tuple(r for r in biochemical_blocks() if r.name in fp_names)
    validate_region_partition(regions, require_full_coverage=False)
    return regions


def edge_only_blocks() -> tuple[SpectralRegion, ...]:
    """Return only the 2 spectral edge blocks (<600 cm^-1 low-wavenumber and >3080 cm^-1 water-OH)."""
    edge_names = {"low_wavenumber", "oh_water"}
    regions = tuple(r for r in biochemical_blocks() if r.name in edge_names)
    validate_region_partition(regions, require_full_coverage=False)
    return regions
