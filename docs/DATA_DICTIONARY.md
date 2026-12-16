# Data dictionary

## `data/participants/IXI_HH_participants.csv`

Participant-level demographics and CAT12 morphometrics (n=154).  
Public columns omit DOB/study dates and unused socio-demographic codes.

| column | meaning | unit |
|--------|---------|------|
| IXI_ID | IXI participant identifier | — |
| directory_id | case folder name (`IXI###-HH-####`) | — |
| AGE | age | years |
| SEX_ID / sex | sex coding as in IXI / analysis | — |
| ETHNIC_ID | ethnicity code (IXI); analysis uses collapsed groups | — |
| HEIGHT, WEIGHT, bmi | anthropometry / BMI (Table S7) | cm, kg, kg/m² |
| TIV | total intracranial volume (CAT12) | mL (cm³) |

## `data/m1/IXI_HH_m1_features_long.csv`

Anatomically defined M1 segment measurements (n=349 paths).

| column | meaning | unit |
|--------|---------|------|
| IXI_ID | participant identifier | — |
| side | left/right | — |
| m1_length | centerline length \(L\) | mm |
| m1_euclid | endpoint Euclidean distance \(L_0\) | mm |
| m1_ti | tortuosity index \(T=L/L_0\) | — |
| (derived) | excess-length ratio \(\rho=T-1\) from `m1_ti - 1` (no stored column) | — |
| m1_radius_* | inner radius \(r_i\) summaries | mm |
| branch_pattern / bifurcation_location | M1 major branch type used in regressions | — |

## `data/periodic_wave/IXI_HH_sin_trend_analysis_dataset.csv`

Interval-level sinusoid-plus-trend results for all analyzable MCA intervals (n=11,808).  
`mca_segment` labels are retained only for `core_inplane==1` (n=275).

| column | meaning | unit |
|--------|---------|------|
| IXI_ID, directory_id, segment_id | keys | — |
| mca_segment | M1 / M2-3 / M4 (only if `core_inplane==1`) | — |
| radius_median_mm | median lumen radius along fitting samples | mm |
| lambda_hat_mm / lambda_hat_s_mm | estimated wavelength | mm |
| amp_comb_mm | combined amplitude \(\hat A\) | mm |
| partial_R2 | partial \(R^2\) of sinusoid beyond linear trend | — |
| coverage_hat | fitted cycle count \(\hat N_{cyc}\) | — |
| R_tan_latent / R_out_latent | tangential / normal squared-displacement fractions (populated; bare `R_tan`/`R_out` columns are empty) | — |
| plane_class | directional class vs brain surface | — |
| core_periodic, core_inplane | qualification flags used in the paper | — |
| AGE, SEX, ethnicity, TIV^{1/3}, side | merged covariates | mixed |

## `data/periodic_wave/core_inplane.csv`

Subset with `core_inplane==1` (n=275).

## `data/simulation/.../P_coupling.npz`

ACTIVE simulation trajectory (\(L_0=100\) mm, \(N=1000\), \(dt=0.01\) yr, \(g=0.35\) mm/yr, \(\mu=0.005\)).

## `data/statistics/*.csv`

Paper-facing regression / piecewise / bootstrap / post hoc summaries
(\(\rho\), length, Euclidean distance; cluster-robust by `IXI_ID`).

## `data/validation/*`

Synthetic-centerline validation summaries for SI Tables S6 / S8
(156-case accuracy; curvature grid; Suite A 432; Suite B 20×500).
