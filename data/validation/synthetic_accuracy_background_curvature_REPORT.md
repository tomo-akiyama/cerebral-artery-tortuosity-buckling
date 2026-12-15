# Background curvature sensitivity (additional grid)

Separate from the main 36 validation suite (156 cases; curved baseline uses **c=0.005** only).
This grid holds amplitude, wavelength, phase, and **post-trim target cycle count** fixed (same convention as 36/stress), and varies only `c`.

## Comparison design

- D = 1.4 mm, target_ds = 0.1 mm
- **n_cycles_target_after_trim = 3.0** (input n_cycles solved per case, as in 36)
- A ∈ [0.5, 1.0, 2.0]
- λ ∈ [10.0, 20.0, 40.0]
- phase ∈ {0, π/2}
- **c = 0.005 (base)** vs **c = 0.01 (extra scope check)** → 18 cases each
- Approximate curvature radius R ≈ 1/(2c): 100 mm vs 50 mm

## Acceptance (all cases)

- c=0.005 (base): **18/18** accepted (rejected 0; median N_true remaining=3.000)
- c=0.01 (extra_scope): **16/18** accepted (rejected 2; median N_true remaining=3.000)

### Rejected at c=0.010

| A | λ | phase | λ̂ | N̂ | reject_reasons |
|---:|---:|---:|---:|---:|---|
| 0.5 | 40 | 0.0000 | 153.65 | 0.813 | `coverage_hat<1.5` |
| 0.5 | 40 | 1.5708 | 153.64 | 0.812 | `coverage_hat<1.5` |

## Recovery on accepted cases

| c | λ abs-rel median | λ abs-rel max | A abs-rel median | A abs-rel max | n with λ err>5% |
|---:|---:|---:|---:|---:|---:|
| 0.005 | 0.350% | 0.564% | 0.698% | 6.111% | 0 |
| 0.01 | 0.461% | 2.099% | 1.924% | 6.222% | 0 |

## Take-home

Stronger background curvature (**c=0.010**) increases conditions where the sinusoid cannot be recovered, but the large wavelength overestimates observed in those failures were **excluded by Core acceptance** (mainly `coverage_hat<1.5`). Accepted cases at either `c` did not retain large λ errors (>5%).

Keep **c=0.005** as the base curved-baseline condition in the main suite; use **c=0.010** only as this additional scope check.

