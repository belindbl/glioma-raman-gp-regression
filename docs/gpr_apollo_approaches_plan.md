# GPR-First Approaches for IDHmut vs. IDHwt Separation on APOLLO Raman Data

## Goal Description

This plan outlines a strictly **Gaussian Process Regression (GPR)** methodology for separating **IDH-mutant (`IDHmut`, LGm 1–3, 21 patients)** from **IDH-wildtype (`IDHwt`, LGm 4–6, 25 patients)** gliomas, with **uncertainty estimation** as the central thesis contribution.

It covers two complementary tracks:
- **Track A (5 Approaches on APOLLO `data/preprocessed.npy`):** Working directly from the already preprocessed 1,167-channel dataset from Lita et al. (*Neuro-Oncology* 2024), explicitly accounting for the mathematical side effects of APOLLO's preprocessing.
- **Track B (5 Approaches from Scratch on `data/raw_merged.npy`):** Redesigning preprocessing from the 1,738 raw spectrometer channels (`50–3399 cm^-1`) specifically to preserve noise statistics, eliminate baseline/clipping artifacts, and extract physics-grounded uncertainty covariates for GPR.

---

## Analysis of the APOLLO Paper and Preprocessing Effects

### 1. Summary of the APOLLO Paper (Lita et al., *Neuro-Oncology* 2024)
- **Objective:** APOLLO (*rAman-based PathOLogy of maLignant gliOma*, `doi:10.1093/neuonc/noae101`, PMCID `PMC11534323`) analyzes label-free spontaneous Raman microscopy maps from archival formalin-fixed, paraffin-embedded (FFPE) glioma slides to distinguish tumor vs. non-tumor regions, classify `IDHmut` vs. `IDHwt`, and resolve DNA methylation subclasses (LGm 1–6 / G-CIMP-high vs. G-CIMP-low).
- **Biochemical findings:** `IDHmut` gliomas exhibit markedly elevated **cholesterol esters / lipid droplets** alongside distinct protein, lipid ($\text{CH}_2/\text{CH}_3$), and DNA/nucleic acid vibrational signatures compared to `IDHwt`.
- **Spatial curation:** Because FFPE tissue maps contain non-tumor tissue, necrosis, paraffin/glass artifacts, and high intra-sample heterogeneity, APOLLO applies unsupervised **DBSCAN** spatial clustering per sample map to isolate coherent tumor-like spectral clusters before downstream classification (SVM / Random Forest).
- **Exact APOLLO preprocessing pipeline** (reconstructed and verified to `< 1e-15` max absolute error against `data/preprocessed.npy` in `src/glioma_raman_gp_regression/raw_preprocessing.py` and `data/raw_apollo_pixel_check.csv`):
  1. **Spectral cropping:** Removes $0\text{--}248.65\ \text{cm}^{-1}$ and the biological silent region $1797.21\text{--}2697.80\ \text{cm}^{-1}$, retaining two disjoint intervals:
     - **Region 1 (Fingerprint + low-wavenumber):** 803 channels ($\sim 249\text{--}1797\ \text{cm}^{-1}$).
     - **Region 2 (High-wavenumber CH + water OH):** 364 channels ($\sim 2698\text{--}3399\ \text{cm}^{-1}$).
  2. **Per-region baseline subtraction:** Applies `airPLS` ($\lambda = 4$, `porder = 1`, `itermax = 15`) independently to Region 1 and Region 2.
  3. **Zero-floor clipping:** Replaces all negative post-baseline values with `0.0` (`np.maximum(corrected, 0.0)`).
  4. **Concatenation:** Joins Region 1 and Region 2 into a single 1,167-channel vector (creating an artificial seam at index 803).
  5. **Global pixel-wise L2 normalization:** Divides each 1,167-channel spectrum by its Euclidean norm ($\|x\|_2 = 1$).

### 2. Direct Consequences of APOLLO Preprocessing for GPR

| Preprocessing Step | Mathematical / Statistical Effect | Consequence for Processing, PCA, Kernels & GPR Uncertainty |
| :--- | :--- | :--- |
| **No cosmic-ray despiking** | Sharp single-channel cosmic spikes remain in raw pixels prior to baseline & L2 scaling. | Spikes distort `airPLS` locally and shrink the rest of the spectrum during L2 normalization. |
| **`airPLS` ($\lambda=4$, order=1)** | Very flexible first-order penalty strips fluorescence aggressively, attenuating broad envelopes while leaving local slope/tilt residuals. | Residual baseline slope variation can dominate top PCs; region-aware derivatives or smoother second-order baselines avoid peak erosion. |
| **Zero-floor clipping (`x >= 0`)** | Truncates negative noise tails, creating sparse exact zeros, asymmetric/skewed noise, and non-smooth kinks. | Violates Gaussian noise assumptions; z-scoring channels (`StandardScaler` before PCA) blows up low-variance zero-clipped channels. |
| **Concatenation seam (idx 803)** | Adjacent indices `802` ($\sim 1797\ \text{cm}^{-1}$) and `803` ($\sim 2698\ \text{cm}^{-1}$) are physically $900\ \text{cm}^{-1}$ apart. | Any smoothing/derivative filter must run **separately per region** (`[:803]` and `[803:]`). Multi-region kernels should respect this physical split. |
| **Global L2 normalization ($\|x\|_2 = 1$)** | Couples Fingerprint and High-Wavenumber amplitudes (strong water/CH band suppresses fingerprint peaks). Every pixel lies on the unit sphere $S^{1166}_+$. | **Mean-of-unit-vectors shrinkage:** Patient mean $\bar{x}_i$ has norm $\|\bar{x}_i\|_2 < 1$ proportional to intra-patient heterogeneity, confounding biochemical direction with tissue heterogeneity unless re-normalized or modeled explicitly. |
| **Discarded silent region (`1797–2698 cm^-1`)** | Removes non-biological channels before modeling. | Discards a direct, peak-free empirical sensor of per-pixel CCD/shot noise floor and SNR (recoverable from `raw_merged.npy`). |
| **Uncurated 2D maps + small $N$ ($N=46$ patients)** | Full maps mix tumor, necrosis, and background; each fold has only ~36–37 training patients. | High-dimensional ARD RBF (`PCA-8 ARD`) overfits lengthscales to bounds (`100.0`) and collapses `WhiteKernel` to `1e-5` (observed in `notebooks/02_fold-internal_PCA_refit.ipynb`), causing severe NLPD blowup (`continuous_nlpd = 13.9`). |

---

## Track A: Five GPR Approaches on APOLLO Preprocessed Data (`data/preprocessed.npy`)

All five approaches operate strictly on `data/preprocessed.npy`, enforce **patient-level stratified nested CV** (zero patient leakage, strictly fold-internal PCA/scalers/calibrators), and remain **100% within the GPR paradigm**.

```mermaid
flowchart LR
    Data["APOLLO preprocessed.npy\n(46 patients, 59 entries, 1167 ch)"] --> A1["A1. Region-Aware Derivative\n+ Low-K PCA + Matern/RQ GPR"]
    Data --> A2["A2. Biochemical Block-Additive\nSpectral GPR (No Global PCA)"]
    Data --> A3["A3. Bag-of-Spectra / Mean-Embedding\nGPR (Entry or DBSCAN Clusters)"]
    Data --> A4["A4. Heteroscedastic Spread-Informed\nGPR (Epistemic vs. Aleatoric)"]
    Data --> A5["A5. Dirichlet-GPR & Student-t GPR\n(Calibrated Binary-Target GPR)"]
    A1 & A2 & A3 & A4 & A5 --> Eval["Unified Patient-Level Nested CV\n(ROC-AUC, RMSE, NLPD, 90% Coverage,\nBrier, ECE, Risk-Coverage Abstention)"]
```

### Approach A1: Region-Aware Savitzky-Golay 1st Derivative + Low-$K$ Fold-Internal PCA + Finite-Smoothness GPR
*Fixes the baseline-tilt residuals and ARD/RBF instability of the current notebook baseline.*

- **Post-processing:** Apply Savitzky-Golay 1st derivative (`window=11`, `polyorder=3`) **independently** on `[:803]` and `[803:]` (never crossing index 803), aggregate to patient mean, and L2 re-normalize the patient mean to remove mean-shrinkage confounding.
- **PCA:** Strictly fold-internal `PCA` without prior channel z-scoring (preserving spectral SNR weighting), selecting $K \in \{4, 6, 8\}$ in the inner CV loop.
- **Kernel:** **Isotropic Matérn-3/2, Matérn-5/2, or Rational Quadratic** (`ConstantKernel * Matern/RQ + WhiteKernel`) with a bounded noise floor (`noise_level_bounds=(1e-2, 2.0)`) and weak log-normal MAP prior on log-hyperparameters to prevent `WhiteKernel` collapse and lengthscale divergence.
- **Uncertainty role:** Clean, stable homoscedastic GPR baseline where epistemic uncertainty reflects true distance in derivative-spectral PC space rather than RBF/ARD overfitting artifacts.

### Approach A2: Multi-Region / Biochemical Block-Additive Spectral GPR (No Global PCA)
*Directly exploits APOLLO's physical two-region structure and biochemical peak findings while avoiding PCA information loss.*

- **Post-processing:** Start from patient means of `preprocessed.npy` and compare:
  1. Standard APOLLO global-L2 patient means, vs.
  2. **Per-region L2 re-normalization** (independently L2-normalizing Fingerprint `[:803]` and High-Wavenumber `[803:]` to undo the cross-region coupling created by APOLLO's global L2 step), and
  3. **Core biochemical subset** (excluding `<600 cm^-1` glass/edge and `>3080 cm^-1` broad water OH, as defined in `src/glioma_raman_gp_regression/spectral_regions.py`).
- **Dimensionality reduction:** None (or optional block-local PCA) — distances are computed directly in each physical block and median-scaled on the training fold.
- **Kernel:** Additive multi-block covariance:
  $$k(x, x') = \sum_{b=1}^{B} \sigma_b^2 \, k_{\text{Matérn-5/2}}\!\left(\frac{d_b(x, x')}{\ell_b}\right) + \sigma_n^2 \delta_{xx'}$$
  evaluated for $B=2$ (Fingerprint + High-Wavenumber) and $B=4$ (core biochemical blocks: nucleic acids/2-HG, aromatic/Amide III, lipid-protein/Amide I, CH stretching).
- **Uncertainty & interpretability role:** Already achieved the highest nested AUC (`0.844`) and lowest RMSE (`0.395`) in `data/07_nested_gpr_family_summary.csv`. Learned block amplitudes $\sigma_b^2$ quantify how much predictive variance and epistemic uncertainty come from lipid/cholesterol-ester bands vs. nucleic-acid/protein bands.

### Approach A3: Bag-of-Spectra / Distribution-Embedding GPR (Entry Bags & DBSCAN Cluster Prototypes)
*Directly addresses APOLLO's 2D spatial heterogeneity and unit-sphere mean shrinkage.*

- **Post-processing:** Instead of averaging all pixels of a patient into one vector, represent each patient $i$ as a bag $B_i = \{x_{i,1}, \dots, x_{i,M_i}\}$ using either:
  - **Entry-level bags** (one mean spectrum per tissue scan entry; 1–4 entries per patient), or
  - **DBSCAN tumor-cluster bags** (per-sample DBSCAN clusters mirroring APOLLO's paper, retaining cluster centroids + cluster weights).
- **PCA:** Strictly fold-internal PCA fit on training-fold bag elements ($K \in \{6, 8\}$), or direct spectral-space distances.
- **Kernel:** **Mean-Embedding Set Kernel** (or **Bhattacharyya / Gaussian-distribution kernel** combining patient mean $\mu_i$ and within-patient PC covariance $\Sigma_i$):
  $$K_{\text{bag}}(B_i, B_j) = \frac{1}{|B_i||B_j|} \sum_{u \in B_i} \sum_{v \in B_j} \sigma_f^2 \, k_{\text{spec}}(u, v)$$
- **Uncertainty role:** Preserves multi-sample / multi-region spread inside the GP covariance itself. In prior nested runs (`data/07_nested_gpr_family_summary.csv`), `patient_entry_bag` achieved the best continuous NLPD (`0.640`) and well-behaved 90% interval coverage (`87.0%`).

### Approach A4: Heteroscedastic & Input-Noise-Propagated GPR (Principled Epistemic vs. Aleatoric Decomposition)
*Directly targets patient-specific uncertainty estimation.*

- **Post-processing:** For each patient $i$, extract both the mean spectrum $\bar{x}_i$ and an explicit **spectral dispersion / quality proxy** $v_i$ derived strictly from the preprocessed pixel map:
  - Mean-vector norm shrinkage $v_i^{\text{sphere}} = 1 - \|\bar{x}_i\|_2^2$ (exact spherical variance of unit-norm APOLLO pixels),
  - Trace of within-patient PC covariance $\text{tr}(\Sigma_{x,i})$, and/or
  - Inverse entry count $1 / M_i$.
- **PCA:** Fold-internal PCA ($K \in \{6, 8\}$) or two-region spectral representation.
- **Kernel & Noise Model:** Replace homoscedastic $\sigma_n^2 I$ with an input-dependent observation variance matrix:
  $$\Sigma_n = \text{diag}\!\left(\sigma_0^2 + \gamma \, \tilde{v}_i\right)$$
  (where $\sigma_0^2, \gamma \ge 0$ are learned by marginal likelihood with MAP regularization), optionally paired with a first-order **Noisy-Input GP (NIGP)** correction $\sigma_{*, \text{input}}^2 = \nabla \mu(\bar{x}_*)^T \Sigma_{x,*} \nabla \mu(\bar{x}_*)$.
- **Uncertainty role:** Cleanly decomposes predictive variance into **epistemic variance** (distance to training cohort in Raman space) and **patient-specific aleatoric variance** (biopsy heterogeneity / scan noise), directly powering **selective abstention (risk-coverage curves)**.

### Approach A5: Dirichlet-Transformed Exact GPR & Student-t Robust GPR (Solving Binary-Target Mismatch Inside GPR)
*Addresses the statistical critique of applying Gaussian-likelihood GPR to binary $y \in \{0, 1\}$ targets without abandoning GPR.*

- **Post-processing & Representation:** Compatible with either Approach A1 (derivative + PCA) or Approach A2 (two-region additive kernel).
- **Two complementary GPR formulations:**
  1. **Dirichlet-Based GPR (Milios et al., NeurIPS 2018):** Maps binary labels $y \in \{0, 1\}$ to a Dirichlet prior $\text{Dir}(\alpha_{\epsilon})$ with concentration $\alpha_\epsilon$, then matches moments to log-normal targets $\tilde{y}_i$ with exact closed-form heteroscedastic variances $\tilde{\sigma}_i^2$. You fit **exact closed-form heteroscedastic GPR** to $(\tilde{y}_i, \tilde{\sigma}_i^2)$ and transform posterior samples back through softmax to obtain properly bounded $[0, 1]$ probabilities, epistemic variance, and calibrated uncertainty — with zero Laplace/EP classification approximation.
  2. **Student-t Likelihood GPR (IRLS):** Replaces Gaussian noise with a heavy-tailed Student-t likelihood ($\nu \in \{3, 4, 5\}$) so outlier patients (such as `HF-1887` or borderline necrotic samples) do not corrupt kernel lengthscales or inflate global predictive variance.
- **Uncertainty role:** Directly solves the bounded-target and outlier-sensitivity problems of vanilla GPR on $\{0, 1\}$ labels, giving a rigorous, literature-backed justification for using GPR instead of GPC in your thesis.

---

## Track B: Five From-Scratch GPR Approaches Starting from Raw Data (`data/raw_merged.npy`)

Starting from `data/raw_merged.npy` (1,738 raw channels, $\sim 50\text{--}3399\ \text{cm}^{-1}$) removes all irreversible constraints imposed by APOLLO's preprocessing (aggressive $\lambda=4$ order-1 `airPLS`, zero-floor clipping, global cross-region L2 coupling, missing despiking, and discarded silent-region noise measurements).

```mermaid
flowchart LR
    Raw["raw_merged.npy\n(46 patients, 59 entries, 1738 ch)"] --> R1["R1. Despiked + Gentle 2nd-Order Baseline\n(No Zero-Clip) + Per-Region Norm -> Matern GPR"]
    Raw --> R2["R2. Baseline-Free Derivative-First\n(Raw SavGol 1st/2nd Deriv) -> Block-Additive GPR"]
    Raw --> R3["R3. Fold-Internal EMSC\n(Baseline + Scale + FFPE) -> Heteroscedastic GPR"]
    Raw --> R4["R4. Silent-Region SNR-Weighted\nAggregation -> Physics-Noise Heteroscedastic GPR"]
    Raw --> R5["R5. Two-Stage GP: 1D GP Spectral\nBaseline/Peak Decomp -> Stage-2 Patient GPR"]
    R1 & R2 & R3 & R4 & R5 --> Eval2["Unified Patient-Level Nested CV\n(Direct A/B Comparison vs. Track A APOLLO)"]
```

### Approach R1: Despiked + Gentle Second-Order Baseline (No Zero-Clipping) + Per-Region Normalization -> Matérn/RQ GPR
*Directly tests whether APOLLO's aggressive $\lambda=4$ `airPLS` + zero-clipping + global L2 norm harms GPR accuracy and uncertainty.*

- **From-scratch preprocessing (per pixel):**
  1. **Cosmic-ray despiking:** Whitaker-Hayes modified z-score on channel-to-channel differences (`|z| > threshold`), replacing isolated spikes by local linear interpolation.
  2. **Spectral cropping:** Retain Fingerprint (`600–1800 cm^-1`, or APOLLO's `249–1797 cm^-1`) and High-Wavenumber CH (`2700–3080 cm^-1`, or `2698–3399 cm^-1`).
  3. **Gentle second-order baseline subtraction:** `AsLS` or `airPLS` with **`porder=2`** and smoother penalty $\lambda \in [10^4, 10^6]$ (or `IModPoly` polynomial order 4–5) per region, removing smooth tissue autofluorescence without eroding broad lipid/protein envelopes.
  4. **No zero-floor clipping:** Retain small negative noise fluctuations around baseline to preserve symmetric, approximately Gaussian channel noise.
  5. **Independent per-region normalization:** Apply L2 or SNV normalization **separately** to Fingerprint and High-Wavenumber so water/CH intensity never rescales fingerprint peaks.
- **PCA & Kernel:** Fold-internal PCA ($K \in \{4, 6, 8\}$) + isotropic Matérn-5/2 or RQ GPR with MAP-regularized noise floor.
- **Uncertainty role:** Removes non-Gaussian zero-clipping distortion and baseline-erosion artifacts at the source, providing a clean spectroscopic benchmark against APOLLO's `preprocessed.npy`.

### Approach R2: Baseline-Free Derivative-First Preprocessing -> Multi-Block Additive GPR
*Eliminates iterative baseline-fitting hyperparameters (`airPLS` $\lambda$, asymmetry weights) completely.*

- **From-scratch preprocessing (per pixel):**
  1. Cosmic-ray despiking on raw channels.
  2. Crop to core active regions (`600–1800 cm^-1` and `2700–3080 cm^-1`).
  3. Apply **Savitzky-Golay 1st or 2nd derivative** (`window=11–15`, `polyorder=3`) **directly to the raw intensity spectrum** inside each region. Smooth polynomial fluorescence backgrounds vanish analytically under differentiation without iterative baseline fitting or zero-clipping.
  4. Per-region L2 normalization, then patient mean (or entry-bag) aggregation.
- **PCA & Kernel:** Direct **2-region or 4-block biochemical additive Matérn-5/2 GPR** (no global PCA).
- **Uncertainty role:** Eliminates baseline-estimator variance completely; tests whether pure peak-slope / peak-curvature distances produce sharper epistemic separation between IDHmut (cholesterol esters / lipid peaks) and IDHwt.

### Approach R3: Fold-Internal Extended Multiplicative Signal Correction (EMSC) -> Heteroscedastic GPR
*A gold-standard physics-based preprocessing method for biomedical/FFPE Raman spectroscopy.*

- **From-scratch preprocessing (strictly fold-internal reference):**
  1. Cosmic-ray despiking + region cropping.
  2. On the **training fold only**, compute the mean reference spectrum $\bar{y}_{\text{ref}}(\tilde{\nu})$ (optionally plus a paraffin/substrate interferent spectrum estimated from background/low-signal pixels).
  3. Fit each pixel (or entry mean) by linear least squares:
     $$y_{\text{raw}}(\tilde{\nu}) = a + b\,\bar{y}_{\text{ref}}(\tilde{\nu}) + c_1 \tilde{\nu} + c_2 \tilde{\nu}^2 + c_3 \tilde{\nu}^3 + e(\tilde{\nu})$$
     and recover the corrected spectrum $y_{\text{EMSC}} = \bar{y}_{\text{ref}} + e / b$, which simultaneously removes additive polynomial fluorescence and multiplicative optical path-length / laser-power scaling.
  4. Extract per-patient optical-fit quality metrics (e.g., mean EMSC residual energy $\|e\|_2^2$ and dispersion of multiplicative factor $b$).
- **PCA & Kernel:** Fold-internal PCA ($K \in \{6, 8\}$) + **Heteroscedastic Matérn-5/2 GPR** using the EMSC fit-residual/scaling spread as the aleatoric noise covariate $\Sigma_n = \text{diag}(\sigma_0^2 + \gamma v_i^{\text{EMSC}})$.
- **Uncertainty role:** Directly translates FFPE optical/baseline quality into patient-specific aleatoric uncertainty without any data leakage.

### Approach R4: Silent-Region SNR-Weighted Pixel Aggregation -> Physics-Noise Heteroscedastic GPR
*Turns the discarded biological silent region (`1797–2698 cm^-1`) into an empirical noise sensor.*

- **From-scratch preprocessing (per pixel):**
  1. Cosmic-ray despiking on all 1,738 raw channels.
  2. **Silent-region noise estimation:** Inside the peak-free silent region (`1850–2650 cm^-1`), detrend with a low-order polynomial (or 1st difference) and compute each pixel's empirical noise standard deviation $\hat{\sigma}_{\text{noise}}(p)$ (via MAD / robust SD).
  3. **Pixel SNR scoring:** Compute $\text{SNR}_p = \text{signal}_{\text{active}}(p) / \hat{\sigma}_{\text{noise}}(p)$ using the baseline-corrected Fingerprint + CH signal amplitude.
  4. **Quality-gated & SNR-weighted aggregation:** Reject empty/glass/saturated pixels (low $\text{SNR}_p$) and form an **inverse-variance / SNR-weighted patient mean** (after gentle baseline correction + per-region L2 norm), while retaining each patient's aggregated noise-to-signal ratio $v_i^{\text{SNR}} = 1 / \overline{\text{SNR}}_i^2$.
- **PCA & Kernel:** Fold-internal PCA or 2-region additive kernel + **Heteroscedastic GPR** with $\Sigma_n = \text{diag}(\sigma_0^2 + \gamma v_i^{\text{SNR}})$.
- **Uncertainty role:** Grounded directly in spectrometer physics — patients with noisier Raman scans or lower tissue signal automatically receive higher aleatoric uncertainty in the GPR posterior.

### Approach R5: Two-Stage Bayesian GPR (1D GP Spectral Baseline/Peak Decomposition -> Stage-2 Patient GPR)
*Unifies both preprocessing and patient-level IDH inference under a single Gaussian Process Regression framework.*

- **Stage 1 — 1D GP Spectral Decomposition (per entry or spatial cluster mean for tractability):**
  1. Despike raw channels and work on the Fingerprint and High-Wavenumber intervals (using the wavenumber axis $\tilde{\nu}$ from `src/glioma_raman_gp_regression/spectral_regions.py`).
  2. Fit a **1D additive GP along wavenumber $\tilde{\nu}$**:
     $$y_{\text{raw}}(\tilde{\nu}) = f_{\text{baseline}}(\tilde{\nu}) + f_{\text{peaks}}(\tilde{\nu}) + \varepsilon$$
     where $k_{\text{baseline}}$ is a long-lengthscale RBF/Matérn kernel ($\ell_{\text{base}} \sim 200\text{--}500\ \text{cm}^{-1}$, smooth fluorescence) and $k_{\text{peaks}}$ is a short-lengthscale Matérn-3/2 or Matérn-5/2 kernel ($\ell_{\text{peak}} \sim 10\text{--}30\ \text{cm}^{-1}$, vibrational Raman peaks).
  3. Extract the closed-form posterior mean of the peak component $\hat{f}_{\text{peaks}}(\tilde{\nu})$ (denoised, baseline-free, no zero-clipping) **and** its integrated posterior variance $v_i^{\text{GP1}} = \frac{1}{D}\sum_d \text{Var}[f_{\text{peaks}}(\tilde{\nu}_d) \mid y_{\text{raw}}]$.
- **Stage 2 — Patient-Level GPR:**
  - Normalize $\hat{f}_{\text{peaks}}$ per region and feed into **Dirichlet-GPR** or **Heteroscedastic Matérn-5/2 / 2-region additive GPR**, passing $v_i^{\text{GP1}}$ as an uncertainty input into Stage-2 observation variance.
- **Uncertainty role:** Propagates uncertainty end-to-end from raw spectral baseline/noise ambiguity all the way to the patient-level IDH prediction, making GPR the unifying backbone of the entire thesis.

---

## Comparison Matrix (Track A vs. Track B)

| Track & Approach | Input Data | Preprocessing / Representation | Kernel & Likelihood | Primary Uncertainty Contribution |
| :--- | :--- | :--- | :--- | :--- |
| **A1. Derivative + Smoothness GPR** | `preprocessed.npy` | Per-region SavGol 1st deriv + patient L2 re-norm + fold PCA | Isotropic Matérn-3/2, 5/2, RQ + bounded noise | Fixes RBF/ARD lengthscale & noise collapse |
| **A2. Biochemical Block-Additive GPR** | `preprocessed.npy` | Standard vs. per-region L2 re-norm; 2 or 4 biochemical blocks | Additive multi-block Matérn-5/2 / RBF | Interpretable block-wise epistemic variance |
| **A3. Bag / Distribution GPR** | `preprocessed.npy` | Entry bags or per-sample DBSCAN cluster bags + fold PCA | Mean-embedding set kernel / Bhattacharyya | Captures multi-entry & spatial tissue heterogeneity |
| **A4. Heteroscedastic / NIGP GPR** | `preprocessed.npy` | Patient mean + spherical variance $1 - \|\bar{x}_i\|_2^2$ | Matérn-5/2 + $\text{diag}(\sigma_0^2 + \gamma v_i)$ | Separates epistemic vs. patient-specific aleatoric uncertainty |
| **A5. Dirichlet-GPR & Student-t GPR** | `preprocessed.npy` | Standard or per-region L2 re-norm + PCA or 2-region | Matérn-5/2 / additive + Dirichlet or Student-t | Exact closed-form bounded probabilities & outlier-robust uncertainty |
| **R1. Despiked + Gentle Baseline GPR** | `raw_merged.npy` | Despike + 2nd-order AsLS/IModPoly (no zero-clip) + per-region norm | Fold PCA + Matérn-5/2 / RQ | Tests whether APOLLO's $\lambda=4$ airPLS & zero-clipping hurt calibration |
| **R2. Baseline-Free Derivative GPR** | `raw_merged.npy` | Despike + raw per-region SavGol 1st/2nd deriv + per-region L2 | Direct 2-region or 4-block additive Matérn-5/2 | Removes baseline-estimator sensitivity completely |
| **R3. Fold-Internal EMSC GPR** | `raw_merged.npy` | Despike + fold-internal EMSC (baseline + scaling + FFPE) | Fold PCA + Heteroscedastic Matérn-5/2 | Propagates optical/FFPE fit quality into aleatoric noise |
| **R4. Silent-Region SNR-Weighted GPR** | `raw_merged.npy` | Despike + silent-region SNR estimation + SNR-weighted aggregation | Fold PCA or 2-region + $\text{diag}(\sigma_0^2 + \gamma / \text{SNR}_i^2)$ | Physics-grounded instrumental noise covariate from silent region |
| **R5. Two-Stage GP (1D GP -> Patient GP)** | `raw_merged.npy` | Despike + 1D additive GP ($k_{\text{long}} + k_{\text{short}}$) baseline/peak split | Stage-2 Dirichlet or Heteroscedastic additive GPR | End-to-end Bayesian uncertainty propagation from raw spectrum to IDH |

---

## Proposed Implementation Structure

### Core Modules
- **`src/glioma_raman_gp_regression/gpr_approaches.py`**: Track A approaches (A1–A5) + unified uncertainty metrics (RMSE, MAE, continuous NLPD, 90% PI coverage/width, ROC-AUC, Brier, Adaptive ECE, risk-coverage abstention AUC).
- **`src/glioma_raman_gp_regression/raw_gpr_approaches.py`**: Track B approaches (R1–R5) operating on `data/raw_merged.npy`.

### Benchmark Runner & Thesis Notebook
- **`scripts/run_gpr_approaches_benchmark.py`**: Repeated patient-stratified nested CV (5 outer folds × 3 seeds) saving summary CSVs to `data/`.
- **`notebooks/03_gpr_approaches_benchmark.ipynb`**: Side-by-side Track A vs. Track B comparison tables, calibration curves, epistemic-vs-aleatoric uncertainty plots, and risk-coverage abstention curves.

---

## Verification Plan

### Automated Tests
- Strict patient disjointness across all outer/inner folds (zero patient leakage, including fold-internal EMSC reference and PCA).
- Symmetry and positive semi-definiteness of all custom kernels (block-additive, bag mean-embedding, heteroscedastic covariance, 1D spectral decomposition GP).
- Valid probability bounds $[0, 1]$ and finite NLPD/Brier/ECE for Dirichlet-GPR and Student-t GPR.
- Region-aware Savitzky-Golay never crosses the index-803 discontinuity.
- Cosmic-ray despiking removes synthetic single-channel spikes without distorting true Raman peaks.

### Manual Verification
- Inspect optimizer convergence diagnostics (confirming zero `WhiteKernel` bound-collapse warnings and stable lengthscales across folds).
- Execute the benchmark notebook end-to-end and verify all thesis summary tables and uncertainty plots.
