# Public CSV column filter

Public release CSVs omit fields that are not required to reproduce the paper
analyses. Research-project originals are unchanged; this tree only carries the
filtered copies.

## Always dropped

- `DOB`, `STUDY_DATE`, `DATE_AVAILABLE`
- `MARITAL_ID`, `OCCUPATION_ID`, `QUALIFICATION_ID`
- `institute`, `anatomical_variants`
- `GM_relative_volume`, `WM_relative_volume`
- Alternate R² threshold flags: `core_*_r2_070`, `core_*_r2_080`

## Participants CSV

- Drops mesh/surface area wide fields (`lt_mesh_*`, `rt_mesh_*`, `lt_surface_*`, `rt_surface_*`)
- **Retains** `lt_m1_*` / `rt_m1_*` measurement columns so
  `01_summarize_M1_morphometrics.py` can rebuild the long table for Table S2
- Retains BMI / anthropometry for Table S7

## Periodic / core_inplane CSVs

- Drops participant-wide M1 duplicate prefixes `lt_m1_*`, `rt_m1_*` (except
  `*_branch_pattern` / `*_bifurcation_location` if present)
- Drops mesh/surface prefixes
- Keeps all interval-level fit / QC / directional fields needed for selection
  (n=11,808 intervals retained; not restricted to the 275 core_inplane rows)

## Re-apply

```bash
python tools/slim_public_release_csvs.py
```

After filtering, verify participant / vessel / interval counts and key
regression coefficients are unchanged (aside from floating-point noise).
