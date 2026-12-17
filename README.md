# Gaussian Process-Based Classification of Glioma Molecular Subtypes Using Raman Spectroscopy

This repository evaluates Gaussian process regression (GPR) approaches for glioma subtype classification and uncertainty estimation.

## Approaches

### GPR Models

- Fold-fitted PCA with a Matérn-5/2 kernel
- Additive GP over four biochemical spectral blocks
- Mean-embedding GP over each patient’s scan-entry spectra
- Heteroscedastic GP using within-patient spectral dispersion
- Two-region additive Dirichlet-GP

### Preprocessing

Raw spectra are spatially despiked, cropped to the Fingerprint and High-Wavenumber regions, and averaged per scan. Each region then receives arPLS baseline subtraction, Savitzky–Golay smoothing, and SNV followed by equal-energy L2 normalization. Patient-level pooling or scan-entry bags are used as required by each model. Fold-fitted steps, including PCA, use training data only.

## Dataset

The APOLLO dataset comprises Raman spectra from FFPE glioma tissue from 46 patients across 59 selected tumor regions. It contains 300,506 spectra, each with 1,738 bands spanning 50–3,399 cm⁻¹, and associated IDH1 mutation status and methylation subtype labels.

Preceding work: [APOLLO](https://github.com/ionpetre/APOLLO)  
Dataset: [Download](https://seafile.utu.fi/f/6b787f5046334c808fc8/?dl=1)
