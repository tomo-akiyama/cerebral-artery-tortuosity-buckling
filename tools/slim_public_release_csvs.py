#!/usr/bin/env python3
"""Re-apply public-release column filters to analysis CSVs (idempotent)."""
from __future__ import annotations

from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

DROP_ALWAYS = {
    "DOB",
    "STUDY_DATE",
    "DATE_AVAILABLE",
    "MARITAL_ID",
    "OCCUPATION_ID",
    "QUALIFICATION_ID",
    "institute",
    "anatomical_variants",
}
DROP_EXACT_EXTRA = {
    "GM_relative_volume",
    "WM_relative_volume",
    "core_candidate_r2_070",
    "core_candidate_r2_080",
    "core_inplane_r2_070",
    "core_inplane_r2_080",
}
# Wide M1 duplicates on interval CSVs only (participants keep lt_m1_/rt_m1_ for Table S2 rebuild).
PERIODIC_DROP_PREFIXES = (
    "lt_m1_",
    "rt_m1_",
    "lt_mesh_",
    "rt_mesh_",
    "lt_surface_",
    "rt_surface_",
)
PARTICIPANT_DROP_PREFIXES = (
    "lt_mesh_",
    "rt_mesh_",
    "lt_surface_",
    "rt_surface_",
)


def should_drop(col: str, *, prefixes) -> bool:
    if col in DROP_ALWAYS or col in DROP_EXACT_EXTRA:
        return True
    if "branch_pattern" in col or "bifurcation_location" in col:
        return False
    return any(col.startswith(p) for p in prefixes)


def slim(path: Path, prefixes) -> None:
    df = pd.read_csv(path, low_memory=False)
    keep = [c for c in df.columns if not should_drop(c, prefixes=prefixes)]
    if keep == list(df.columns):
        print(f"{path.name}: unchanged ({len(keep)} cols, n={len(df)})")
        return
    df[keep].to_csv(path, index=False)
    print(f"{path.name}: {len(df.columns)} -> {len(keep)} cols, n={len(df)}")


def main() -> None:
    slim(ROOT / "data/participants/IXI_HH_participants.csv", PARTICIPANT_DROP_PREFIXES)
    for rel in (
        "data/periodic_wave/IXI_HH_sin_trend_analysis_dataset.csv",
        "data/periodic_wave/core_inplane.csv",
    ):
        slim(ROOT / rel, PERIODIC_DROP_PREFIXES)


if __name__ == "__main__":
    main()
