"""Функція 1. Автоматичний EDA.

Усі числа рахує pandas (profile_dataframe). LLM отримує готовий профіль
і пише лише текстову інтерпретацію (run_eda).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import prompts
from .schemas import EDAReport
from .utils import boolean_like, detect_date_columns, is_id_column, r, to_json
from .verify import check_report, collect_numbers


def profile_dataframe(df: pd.DataFrame) -> dict:
    if df.empty:
        raise ValueError("Датасет порожній: немає жодного рядка.")
    n = len(df)
    date_cols = set(detect_date_columns(df))
    profile: dict = {
        "rows": n,
        "columns": df.shape[1],
        "duplicate_rows": int(df.duplicated().sum()),
        "memory_mb": r(df.memory_usage(deep=True).sum() / 1e6, 3),
        "columns_info": [],
    }
    for c in df.columns:
        s = df[c]
        missing = int(s.isna().sum())
        info: dict = {
            "name": c,
            "dtype": str(s.dtype),
            "missing": missing,
            "missing_pct": r(missing / n * 100, 3),
            "unique": int(s.nunique(dropna=True)),
        }
        if info["unique"] <= 1:
            info["flag"] = "constant"
        if c in date_cols:
            d = pd.to_datetime(s, errors="coerce")
            info["kind"] = "date"
            info["min"] = r(d.min())
            info["max"] = r(d.max())
            span = d.dt.normalize().value_counts()
            info["distinct_days"] = int(len(span))
            # частка записів до 99% найпізнішого — ловить «хвости» зі старими датами
            p1 = d.quantile(0.01)
            info["share_before_p1"] = r((d < p1).mean() * 100, 3)
            info["p1_date"] = r(p1)
        elif is_id_column(df, c):
            info["kind"] = "id"
            info["is_unique"] = bool(s.is_unique)
        elif boolean_like(s):
            info["kind"] = "boolean"
            num = s.map({"True": 1, "False": 0, True: 1, False: 0}).astype(float)
            info["true_share_pct"] = r(num.mean() * 100, 3)
        elif pd.api.types.is_numeric_dtype(s):
            x = s.dropna().astype(float)
            q1, q3 = x.quantile([0.25, 0.75])
            iqr = q3 - q1
            outliers = int(((x < q1 - 3 * iqr) | (x > q3 + 3 * iqr)).sum()) if iqr > 0 else 0
            info.update({
                "kind": "numeric",
                "mean": r(x.mean()), "median": r(x.median()), "std": r(x.std()),
                "min": r(x.min()), "p25": r(q1), "p75": r(q3), "p99": r(x.quantile(0.99)),
                "max": r(x.max()), "zeros_pct": r((x == 0).mean() * 100, 3),
                "negative": int((x < 0).sum()),
                "skew": r(x.skew(), 3),
                "outliers_3iqr": outliers,
            })
        else:
            vc = s.astype("string").value_counts(dropna=True)
            info["kind"] = "categorical"
            info["top_values"] = {str(k): {"count": int(v), "pct": r(v / n * 100, 3)}
                                  for k, v in vc.head(6).items()}
            info["top1_share_pct"] = r(vc.iloc[0] / n * 100, 3) if len(vc) else None
            # підозрілі значення: «unknown», порожні рядки, різний регістр
            lowered = vc.index.str.strip().str.lower()
            info["case_or_space_variants"] = int(len(vc) - lowered.nunique())
            susp = vc[lowered.isin(["unknown", "none", "null", "nan", "", "n/a", "-"])]
            if len(susp):
                info["placeholder_values"] = {str(k): int(v) for k, v in susp.items()}
        profile["columns_info"].append(info)
    return profile


def run_eda(df: pd.DataFrame, llm, name: str = "dataset") -> dict:
    profile = profile_dataframe(df)
    user = prompts.EDA_USER.format(name=name, profile_json=to_json(profile))
    report: EDAReport = llm.generate_json(prompts.EDA_SYSTEM, user, EDAReport)
    allowed = collect_numbers(profile)
    return {
        "profile": profile,
        "report": report,
        "verification": check_report(report, allowed),
        "prompt": user,
    }
