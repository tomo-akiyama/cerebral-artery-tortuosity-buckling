#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Age-related arterial visibility regressions for Figure S6 legend coefficients.

Standalone: loads the public periodic-wave CSV, aggregates to participant level,
and prints univariable / multivariable AGE slopes for
  - total MCA (vessel) length
  - interval count
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Optional, Sequence

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

STATISTICS_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = STATISTICS_ROOT.parent
PUBLIC_CSV = (
    PROJECT_ROOT / "data" / "periodic_wave" / "IXI_HH_sin_trend_analysis_dataset.csv"
)


def _match_level(series: pd.Series, target: str) -> Optional[str]:
    for value in series.dropna().unique():
        if str(value).strip().lower() == target.strip().lower():
            return str(value)
    return None


def _first_value(series: pd.Series):
    kept = series.dropna()
    return kept.iloc[0] if len(kept) else pd.NA


def aggregate_subject_level(df: pd.DataFrame) -> pd.DataFrame:
    required = ["IXI_ID", "AGE", "total_vessel_length"]
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    sub = df.copy()
    sub["IXI_ID"] = sub["IXI_ID"].astype(str)
    sub["_row"] = 1
    parts = {
        "AGE": ("AGE", _first_value),
        "n_total": ("_row", "sum"),
        "total_vessel_length": ("total_vessel_length", _first_value),
    }
    for column in ("sex", "ethnicity_group", "TIV_cuberoot"):
        if column in sub.columns:
            parts[column] = (column, _first_value)

    out = sub.groupby("IXI_ID", dropna=False).agg(**parts).reset_index()
    out["AGE"] = pd.to_numeric(out["AGE"], errors="coerce")
    out["n_total"] = pd.to_numeric(out["n_total"], errors="coerce")
    out["total_vessel_length"] = pd.to_numeric(
        out["total_vessel_length"], errors="coerce"
    )
    if "TIV_cuberoot" in out.columns:
        out["TIV_cuberoot"] = pd.to_numeric(out["TIV_cuberoot"], errors="coerce")
    out = out.dropna(subset=["AGE", "n_total", "total_vessel_length"])
    return out.loc[out["n_total"] > 0].copy()


def load_participant_frame(
    project_root: Optional[Path] = None,
) -> tuple[pd.DataFrame, Path]:
    root = PROJECT_ROOT if project_root is None else Path(project_root)
    csv_path = root / "data" / "periodic_wave" / "IXI_HH_sin_trend_analysis_dataset.csv"
    if not csv_path.is_file():
        raise FileNotFoundError(f"Formal analysis CSV not found: {csv_path}")
    raw = pd.read_csv(csv_path, low_memory=False)
    return aggregate_subject_level(raw), csv_path


def covariate_terms(df: pd.DataFrame, *, include_vessel_length: bool) -> list[str]:
    terms: list[str] = []
    if "sex" in df.columns:
        sex_ref = _match_level(df["sex"], "Female")
        terms.append(
            f"C(sex, Treatment(reference='{sex_ref}'))"
            if sex_ref is not None
            else "C(sex)"
        )
    if "ethnicity_group" in df.columns:
        eth_ref = _match_level(df["ethnicity_group"], "White")
        terms.append(
            f"C(ethnicity_group, Treatment(reference='{eth_ref}'))"
            if eth_ref is not None
            else "C(ethnicity_group)"
        )
    if "TIV_cuberoot" in df.columns:
        terms.append("TIV_cuberoot")
    if include_vessel_length and "total_vessel_length" in df.columns:
        terms.append("total_vessel_length")
    return terms


def _columns_in_terms(terms: Sequence[str]) -> list[str]:
    columns: list[str] = []
    for term in terms:
        if term in {"TIV_cuberoot", "total_vessel_length"}:
            columns.append(term)
        elif term.startswith("C(sex"):
            columns.append("sex")
        elif term.startswith("C(ethnicity_group"):
            columns.append("ethnicity_group")
    return columns


def fit_age_ols(df: pd.DataFrame, y_col: str, cov_terms: Iterable[str]):
    terms = list(cov_terms)
    cov_str = " + ".join(terms)
    formula = f"{y_col} ~ AGE + {cov_str}" if cov_str else f"{y_col} ~ AGE"
    subset = ["AGE", y_col, *_columns_in_terms(terms)]
    work = df.dropna(subset=subset).copy()
    if len(work) < 3 or work["AGE"].nunique() < 2:
        raise ValueError(f"{y_col}: insufficient complete cases")
    return smf.ols(formula, data=work).fit(), work


def _print_age(res, *, n_participants: int) -> None:
    beta = float(res.params["AGE"])
    ci_low, ci_high = res.conf_int().loc["AGE"]
    p_value = float(res.pvalues["AGE"])
    print(
        f"  AGE: beta={beta:.6f} CI=[{float(ci_low):.6f}, {float(ci_high):.6f}] "
        f"p={p_value:.5g} N={n_participants}"
    )


def _fit_and_print(
    agg: pd.DataFrame,
    *,
    model_id: str,
    y_col: str,
    include_vessel_length: bool,
) -> None:
    terms = covariate_terms(agg, include_vessel_length=include_vessel_length)
    for label, cov_terms in (("univariable", []), ("multivariable", terms)):
        res, work = fit_age_ols(agg, y_col, cov_terms)
        covariates = ", ".join(cov_terms) if cov_terms else "(none)"
        print(f"{model_id} {label}")
        print(f"  outcome: {y_col}")
        print(f"  Covariates: {covariates}")
        print(f"  formula: {res.model.formula}")
        _print_age(res, n_participants=len(work))
        if not np.isfinite(float(res.params["AGE"])):
            raise RuntimeError(f"{model_id} {label}: AGE coefficient unavailable")


def main() -> None:
    agg, csv_path = load_participant_frame(PROJECT_ROOT)
    print(f"input: {csv_path}")
    print(f"participants: {len(agg)}; intervals: {int(agg['n_total'].sum())}")
    _fit_and_print(
        agg,
        model_id="a_total_vessel_length",
        y_col="total_vessel_length",
        include_vessel_length=False,
    )
    _fit_and_print(
        agg,
        model_id="b_segment_count",
        y_col="n_total",
        include_vessel_length=True,
    )


if __name__ == "__main__":
    main()
