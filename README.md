# Cerebral artery tortuosity and growth-driven buckling

Public reproducibility companion for the manuscript:

> **Growth-driven mechanical buckling as a mechanism of age-related tortuosity in human cerebral arteries.**  
> Akiyama T., Yoshimoto K., Miura T. (PNAS Nexus submission)

Repository purpose: keep the code and processed data needed to reproduce the
**main text and SI Appendix** analyses, figures, and tables. Exploratory /
superseded analyses are not shipped in this public tree.

Intended remote: https://github.com/tomo-akiyama/cerebral-artery-tortuosity-buckling  

This repository does **not** redistribute IXI MRI volumes. Download IXI
separately if you need to regenerate meshes or centerlines from raw images.

## Licenses

| Content | License |
|---------|---------|
| Source code | MIT (`LICENSE`) |
| IXI-derived CSVs (`data/participants`, `data/m1`, `data/periodic_wave`) | CC BY-SA 3.0 (`LICENSE-DATA`) |
| Simulation outputs & analysis summaries (`data/simulation`, `data/statistics`, `data/validation`) | CC BY 4.0 (`LICENSE-DATA`) |

## Environment and external software

- Python **3.10** (see `environment.yml`)
- Key packages: NumPy, SciPy, pandas, statsmodels, scikit-image, VTK, **VMTK 1.5.0**, PyMeshLab, PyVista, ANTsPy, brainextractor
- External (not in Conda): **MATLAB + SPM12/CAT12 12.9**, **3D Slicer 5.6**

```bash
conda env create -f environment.yml
conda activate cerebral-tortuosity-buckling
```

VMTK requires an **x86_64** Conda stack (use Rosetta on Apple Silicon).

**Import note:** do not place a project folder named `statistics` on `sys.path`.
This tree uses `08_statistics/` only (no `statistics` symlink), so the Python
standard library `statistics` module loads correctly (required by seaborn).

## Directory layout

| Directory | Role |
|-----------|------|
| `01_preprocessing/` | Resample, MRA denoising/N4/BET, registration, hysteresis segmentation |
| `02_segmentation/` | Notes for manual 3D Slicer QC |
| `03_mesh/` | Brain-surface remesh; vessel marching cubes / Taubin / Butterfly |
| `04_centerline/` | VMTK centerline extraction, smoothing, resampling |
| `05_m1_analysis/` | Limen-insulae M1 definition and M1 morphometrics |
| `06_periodic_wave/sin_trend/` | Quadratic baseline, Bishop frame, sinusoid-plus-trend, QC, directional class |
| `07_validation/` | Synthetic-centerline validation runners + pointers to shipped summaries |
| `08_statistics/` | Regressions (`analysis/`), paper figures (`figure_scripts/`), tables (`table_scripts/`) |
| `09_simulation/` | Growth-driven buckling PDE, grid search for \(g,\mu\), simulation figures |
| `10_figures/` | Shared plotting config (`figures` symlink → here) |
| `data/` | Processed tables + ACTIVE simulation `.npz` + validation summaries |
| `lib/` | Shared utilities |
| `docs/` | CAT12 notes, data dictionary, public CSV column filter |
| `tools/` | Helpers (e.g. re-apply public CSV column filters) |

Symlinks: `simulation` → `09_simulation`, `figures` → `10_figures`.

## IXI Dataset

https://brain-development.org/ixi-dataset/  

Use the Hammersmith Hospital (HH) 3 T subset with paired MRA and T1WI (CC BY-SA 3.0).
Cohort for this paper: **154** participants, **349** M1 paths, **11,808** MCA
intervals (of which **275** predominantly tangential / `core_inplane==1`).

## From raw images to analysis CSVs

1. Download IXI HH MRA + T1WI.  
2. `01_preprocessing/run_mri_preprocessing.py` — 0.5 mm B-spline; MRA denoise (`p=1,r=3`), N4, BET (`bt=0.45`), TRSAA→SyNOnly; hysteresis 99.9/98.5.  
3. CAT12 on resampled T1 (GUI; `docs/CAT12_NOTES.md`).  
4. `03_mesh/run_surface_remesh.py` — isotropic remesh (10 iter, 0.33 mm).  
5. Manual mask QC in 3D Slicer (`02_segmentation/README.md`).  
6. `03_mesh/run_mesh_generation.py` — marching cubes; remove ≤62.5 mm³; Taubin; Butterfly×2.  
7. `04_centerline/run_centerline_extraction.py` — VMTK; smooth 1.2×100; resample 0.1 mm.  
8. `05_m1_analysis/` — M1 endpoints and \(L\), \(L_0\), \(T\), \(\rho=T-1\), \(r_i\).  
9. `06_periodic_wave/sin_trend/01_*.py` → `03_*.py` → `04_*.py` — periodic-wave quantification (\(R_{\tan}>0.75\), etc.).  

**Shipped CSVs already cover steps 8–9 outputs** needed for statistics and paper figures without raw MRI.

## Reproduce statistics from shipped CSVs

From the repository root (after activating the Conda env):

```bash
# M1 morphometrics / univariable / multivariable (+ SI post hoc sensitivity)
python 08_statistics/analysis/01_summarize_M1_morphometrics.py
python 08_statistics/analysis/02_m1_ols_cluster_univariate_analysis.py
python 08_statistics/analysis/03_m1_ols_cluster_multivariable_analysis.py

# Periodic-wave primary models (wavelength–diameter, amplitude, SI tables)
python 08_statistics/analysis/11_model_validation.py

# Age-related arterial visibility (Figure S6 coefficients in legend)
python 08_statistics/analysis/13_age_related_visibility.py

# Paper figures
python 08_statistics/figure_scripts/Figure_M1_Length_EuclidDistance_rho_wavelength_scaling.py  # Fig. 4
python 08_statistics/figure_scripts/Figure_M1_rho_nonlinear_patterns.py                        # Fig. S3
python 08_statistics/figure_scripts/Figure_age_related_visibility.py                           # Fig. S6
python 08_statistics/figure_scripts/Figure_age_sex_distribution.py                             # Fig. S8

# Simulation figures (reads shipped ACTIVE .npz)
python 09_simulation/simulation_figure_config.py
```

Default analysis CSV: `data/periodic_wave/IXI_HH_sin_trend_analysis_dataset.csv`  
ACTIVE simulation:  
`data/simulation/buckling_simulation_P_coupling_age_20to80years_mu0p005_g0p35/P_coupling.npz`

Post hoc sensitivity CSVs (SI / Table S3 footnote):

- `data/statistics/rho_extreme_observation.csv` — excluded segment (IXI 216, left; \(\rho\approx1.52\))
- `data/statistics/rho_linear_AGE_excluding_extreme.csv` — full vs excluded AGE slopes

## Synthetic centerline validation

Shipped summaries under `data/validation/` (large per-case Monte Carlo dumps omitted):

| File | Paper role |
|------|------------|
| `synthetic_accuracy_156_cases.csv` (+ overall / by-variant summaries) | Accuracy across amplitudes, wavelengths, phases (156 / 153 qualified) |
| `synthetic_accuracy_background_curvature_*.csv` | Background curvature \(c=0.005\) and \(c=0.010\) (18 each) |
| `accuracy_summary_suite_A.csv` | Cycle-count accuracy: **9** targets × 48 = **432** cases (**240** qualified) |
| `summary_suite_B_monte_carlo.csv` / `summary_suite_B_by_replicate.csv` | Procedure-induced bias: **20** replicates × **500** = **120,000** planned |
| `length_selection_metadata.json` | Formal Suite B settings (`n_per_replicate=500`, `n_replicates=20`, `seed=0`) |

Regenerate with scripts under `07_validation/` / `06_periodic_wave/sin_trend/`
(`10_*`–`14_*` runners). Suite B CLI defaults match the paper
(`--seed 0 --n-replicates 20 --n-per-replicate 500`; clinical CSV under
`data/periodic_wave/`).

## Numerical simulation

- Governing equation + ACTIVE trajectory: `09_simulation/buckling_simulation_P_coupling.py`
- Parameter selection (\(g\), \(\mu\)): `09_simulation/grid_search_g_mu_P_coupling.py`
- Figures 3 / S2: `09_simulation/Figure_*.py` via `simulation_figure_config.py`
- Do not re-tune \(g=0.35\), \(\mu=0.005\) when reproducing published panels.

## Figure / Table ↔ code ↔ data

| Paper item | Code | Primary input |
|------------|------|---------------|
| Fig. 3A–E, S2 | `09_simulation/Figure_*.py`, `simulation_figure_config.py` | `data/simulation/.../P_coupling.npz` |
| Fig. 4A–C | `Figure_M1_Length_EuclidDistance_rho_wavelength_scaling.py` | M1 CSV + periodic cohort |
| Fig. S3 | `Figure_M1_rho_nonlinear_patterns.py` | M1 CSV (\(\rho\), spline df=2) |
| Fig. S6 | `Figure_age_related_visibility.py` | periodic analysis CSV |
| Fig. S8 | `Figure_age_sex_distribution.py` | participants CSV |
| Table S2 | `01_summarize_M1_morphometrics.py` / table scripts | M1 CSV (\(L,L_0,T,\rho,r_i\)) |
| Table S3 | `Table_m1_multivariable.py` + `03_...py` (+ post hoc CSVs) | M1 CSV |
| Table S4 | `Table_m1_piecewise_models_rho.py` | `rho_candidate_breakpoint_*.csv` |
| Wavelength / amplitude SI tables | `11_model_validation.py` | periodic CSV / `core_inplane.csv` |
| Table S6 / S8 | validation summaries above | `data/validation/` |
| Schematics (MIP, anatomy, workflow) | **not generated by code** | assembled outside this repo (e.g. PowerPoint) |

## Public data contents and units

See `docs/DATA_DICTIONARY.md`. Column filters for public release:
`docs/PUBLIC_CSV_COLUMN_FILTER.md` and `tools/slim_public_release_csvs.py`.

## Manual figure finishing

Some main/SI schematic panels (anatomy overlays, workflow diagrams) are edited
outside Python. Code-produced PDFs may still need panel lettering or layout
assembly in a graphics tool before journal submission.

## Citation

See `CITATION.cff`. Cite the IXI Dataset when using IXI-derived tables.

## Contact

Tomoaki Akiyama — corresponding contact listed in the manuscript.

## Notes

- MCA anatomical labels (`mca_segment`) are retained only for `core_inplane==1` intervals (n=275).
- Cursor (Anysphere) assisted preparation of this public release.
