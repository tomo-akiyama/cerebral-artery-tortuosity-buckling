# Validation (synthetic centerlines)

Accuracy tests and length-selection / procedure-bias checks for the
sinusoid-plus-trend pipeline live in `../06_periodic_wave/sin_trend/`
(scripts `10_*`–`14_*`).

## Shipped summaries (`../data/validation/`)

| File | Formal setting |
|------|----------------|
| `synthetic_accuracy_156_cases.csv` | 156 cases; 153 `core_all` |
| `synthetic_accuracy_background_curvature_*.csv` | \(c=0.005\) and \(0.010\), 18 each |
| `accuracy_summary_suite_A.csv` | 9 cycle targets × 48 = 432 (240 qualified); excludes exploratory 1.45/1.55 |
| `summary_suite_B_monte_carlo.csv` | Monte Carlo slope summaries (matches Table S6) |
| `summary_suite_B_by_replicate.csv` | 20 replicates × 500 planned cases |
| `length_selection_metadata.json` | `n_replicates=20`, `n_per_replicate=500`, `seed=0` |

Large per-case Monte Carlo dumps are **not** shipped. Re-run the scripts above to
regenerate full outputs locally. Prefer paper settings over script defaults
(Suite B paper uses **500** cases/replicate, not a smaller smoke default).
