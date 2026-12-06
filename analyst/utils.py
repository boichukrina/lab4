"""Спільні допоміжні функції: типи колонок і JSON-безпечні числа."""
from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd


def r(x, digits: int = 4):
    """Округлення до значущих цифр + перетворення numpy-типів у звичайні (для JSON)."""
    if x is None:
        return None
    if isinstance(x, (np.bool_, bool)):
        return bool(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating, float)):
        x = float(x)
        if not math.isfinite(x):
            return None
        if x == 0:
            return 0.0
        if abs(x) >= 10 ** digits:
            return round(x, 1)
        return float(f"{x:.{digits}g}")
    if isinstance(x, pd.Timestamp):
        return x.strftime("%Y-%m-%d")
    return x


def to_json(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, indent=1, default=str)


def is_id_column(df: pd.DataFrame, col: str) -> bool:
    name = col.lower()
    if name in ("id", "uid", "userid") or name.endswith("_id"):
        return True
    s = df[col]
    return pd.api.types.is_integer_dtype(s) and s.nunique() > 0.9 * len(s) and len(s) > 100


def detect_date_columns(df: pd.DataFrame) -> list[str]:
    cols = []
    for c in df.columns:
        s = df[c]
        if pd.api.types.is_datetime64_any_dtype(s):
            cols.append(c)
            continue
        if s.dtype == object or pd.api.types.is_string_dtype(s):
            sample = s.dropna().astype(str).head(200)
            if len(sample) == 0 or not sample.str.match(r"^\d{4}-\d{2}-\d{2}").mean() > 0.9:
                continue
            parsed = pd.to_datetime(sample, errors="coerce")
            if parsed.notna().mean() > 0.9:
                cols.append(c)
    return cols


def parse_dates(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for c in detect_date_columns(df):
        df[c] = pd.to_datetime(df[c], errors="coerce")
    return df


def boolean_like(s: pd.Series) -> bool:
    if pd.api.types.is_bool_dtype(s):
        return True
    vals = set(s.dropna().unique().tolist())
    return 0 < len(vals) <= 2 and vals <= {True, False, 0, 1, "True", "False"}


def dimension_columns(df: pd.DataFrame, max_unique: int = 60) -> list[str]:
    """Категоріальні колонки, придатні для розрізів."""
    dates = set(detect_date_columns(df))
    dims = []
    for c in df.columns:
        if c in dates or is_id_column(df, c):
            continue
        s = df[c]
        nun = s.nunique(dropna=True)
        if nun < 2:
            continue
        if pd.api.types.is_bool_dtype(s) or s.dtype == object or pd.api.types.is_string_dtype(s) \
                or isinstance(s.dtype, pd.CategoricalDtype):
            if nun <= max_unique or c.lower() in ("country", "country_name"):
                dims.append(c)
    return dims


def metric_columns(df: pd.DataFrame) -> list[str]:
    """Числові або булеві колонки, які можна усереднювати як метрику."""
    dates = set(detect_date_columns(df))
    out = []
    for c in df.columns:
        if c in dates or is_id_column(df, c):
            continue
        s = df[c]
        if boolean_like(s) or (pd.api.types.is_numeric_dtype(s) and s.nunique() > 2):
            out.append(c)
    return out


def as_numeric(s: pd.Series) -> pd.Series:
    if s.dtype == object:
        s = s.map({"True": 1, "False": 0, True: 1, False: 0}).astype(float)
    return s.astype(float)
