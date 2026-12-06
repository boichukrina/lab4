"""Функція 2. Генерація гіпотез.

1) build_facts: pandas перебирає розрізи (сегмент × метрика) і дні, знаходить найсильніші
   відхилення від середнього та аномальні дні. Кожен факт отримує id (F1, F2, ...).
2) suggest_hypotheses: LLM формулює гіпотези ТІЛЬКИ з посиланнями на ці факти.
3) Програмна перевірка: існують fact_ids, а числа в тексті збігаються з числами у фактах.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from . import prompts
from .schemas import HypothesesReport
from .utils import as_numeric, boolean_like, detect_date_columns, dimension_columns, metric_columns, r, to_json
from .verify import check_report, collect_numbers

WEEKDAYS_UA = ["понеділок", "вівторок", "середа", "четвер", "пʼятниця", "субота", "неділя"]


def _segment_facts(df: pd.DataFrame, dims: list[str], metrics: list[str], min_n: int) -> list[dict]:
    facts = []
    for m in metrics:
        y = as_numeric(df[m])
        overall = y.mean()
        if not np.isfinite(overall) or overall == 0:
            continue
        is_rate = boolean_like(df[m])
        for d in dims:
            if d == m:
                continue
            if boolean_like(df[d]):
                # тавтологія: «у платників виручка більша» — розріз фактично дорівнює метриці
                dflag = as_numeric(df[d]).fillna(0) > 0
                if ((y.fillna(0) > 0) == dflag).mean() > 0.95:
                    continue
            g = pd.DataFrame({"seg": df[d].astype("string").fillna("(пропуск)"), "y": y})
            agg = g.groupby("seg")["y"].agg(["mean", "size"])
            agg = agg[agg["size"] >= min_n]
            if len(agg) < 2:
                continue
            for seg, row in agg.iterrows():
                ratio = row["mean"] / overall
                if ratio <= 0 or not np.isfinite(ratio):
                    continue
                # сила відхилення з урахуванням розміру сегмента
                score = abs(math.log(ratio)) * math.sqrt(row["size"] / len(df))
                facts.append({
                    "type": "segment_vs_overall",
                    "metric": m,
                    "metric_kind": "частка (rate)" if is_rate else "середнє",
                    "dimension": d,
                    "segment": str(seg),
                    "segment_value": r(row["mean"]),
                    "overall_value": r(overall),
                    "ratio_to_overall": r(ratio, 3),
                    "segment_rows": int(row["size"]),
                    "segment_share_pct": r(row["size"] / len(df) * 100, 3),
                    "_score": score,
                })
    return facts


def _date_facts(df: pd.DataFrame, date_col: str) -> list[dict]:
    d = pd.to_datetime(df[date_col], errors="coerce").dt.normalize()
    daily = d.value_counts().sort_index()
    if len(daily) < 7:
        return []
    facts = []
    med = daily.median()
    mad = (daily - med).abs().median() or 1
    z_all = (daily - med) / (1.4826 * mad)
    # лише 3 найсильніші аномальні дні, щоб вони не витіснили інші факти
    for day in z_all[z_all.abs() >= 3].abs().sort_values(ascending=False).index[:3]:
        cnt, z = daily[day], z_all[day]
        if True:
            facts.append({
                "type": "anomalous_day",
                "date_column": date_col,
                "date": r(day),
                "rows_that_day": int(cnt),
                "median_rows_per_day": r(med),
                "ratio_to_median": r(cnt / med, 3),
                "_score": min(abs(z), 30) / 10,
            })
    # перший і другий половини періоду — тренд
    half = len(daily) // 2
    a, b = daily.iloc[:half].mean(), daily.iloc[half:].mean()
    facts.append({
        "type": "trend",
        "date_column": date_col,
        "period": f"{r(daily.index.min())} — {r(daily.index.max())}",
        "avg_rows_per_day_first_half": r(a),
        "avg_rows_per_day_second_half": r(b),
        "change_pct": r((b / a - 1) * 100, 3) if a else None,
        "_score": abs(math.log(b / a)) if a and b else 0,
    })
    wd = daily.groupby(daily.index.dayofweek).mean()
    if len(wd) == 7:
        top, low = wd.idxmax(), wd.idxmin()
        facts.append({
            "type": "weekday_pattern",
            "date_column": date_col,
            "max_weekday": WEEKDAYS_UA[top],
            "max_avg_rows": r(wd[top]),
            "min_weekday": WEEKDAYS_UA[low],
            "min_avg_rows": r(wd[low]),
            "max_to_min_ratio": r(wd[top] / wd[low], 3),
            "_score": abs(math.log(wd[top] / wd[low])) / 2,
        })
    return facts


def build_facts(df: pd.DataFrame, max_facts: int = 35, min_n: int | None = None) -> list[dict]:
    if df.empty:
        raise ValueError("Датасет порожній: немає з чого будувати гіпотези.")
    min_n = min_n or max(100, int(len(df) * 0.002))
    dims = dimension_columns(df, max_unique=40)
    metrics = metric_columns(df)
    facts = [f for f in _segment_facts(df, dims, metrics, min_n)
             if not f["dimension"].startswith(f["metric"])]  # age vs age_group — тавтологія
    facts.sort(key=lambda f: f["_score"], reverse=True)
    # Різноманітність: по черзі беремо найкращий факт кожного розрізу (round-robin),
    # не більше 3 на пару (метрика, розріз) — інакше перемагає один розріз з великими сегментами.
    by_dim: dict[str, list] = {}
    for f in facts:
        by_dim.setdefault(f["dimension"], []).append(f)
    seen: dict = {}
    picked = []
    while any(by_dim.values()) and len(picked) < max_facts:
        for d in list(by_dim):
            while by_dim[d]:
                f = by_dim[d].pop(0)
                key = (f["metric"], d)
                if seen.get(key, 0) < 3:
                    seen[key] = seen.get(key, 0) + 1
                    picked.append(f)
                    break
    # дати: беремо колонки, що не дублюють одна одну (pay_dt і pay_date — той самий день)
    used_days = []
    for dc in detect_date_columns(df):
        days = pd.to_datetime(df[dc], errors="coerce").dt.normalize()
        if any(days.equals(u) for u in used_days):
            continue
        used_days.append(days)
        picked.extend(_date_facts(df, dc))
        if len(used_days) == 2:
            break
    picked.sort(key=lambda f: f["_score"], reverse=True)
    picked = picked[:max_facts]
    for i, f in enumerate(picked, 1):
        f.pop("_score", None)
        f["id"] = f"F{i}"
    return [{"id": f.pop("id"), **f} for f in picked]


def suggest_hypotheses(df: pd.DataFrame, llm, name: str = "dataset", context: str = "",
                       n: int = 7) -> dict:
    facts = build_facts(df)
    if not facts:
        raise ValueError("Не знайдено жодного значущого відхилення — датасет замалий або однорідний.")
    system = prompts.HYPOTHESES_SYSTEM.format(n=n)
    user = prompts.HYPOTHESES_USER.format(name=name, rows=len(df), context=context or "немає",
                                          facts_json=to_json(facts))
    report: HypothesesReport = llm.generate_json(system, user, HypothesesReport)

    by_id = {f["id"]: f for f in facts}
    checked = []
    for h in report.hypotheses:
        known = [fid for fid in h.fact_ids if fid in by_id]
        unknown = [fid for fid in h.fact_ids if fid not in by_id]
        # числа перевіряємо проти фактів, на які гіпотеза посилається (а не проти всіх)
        allowed = collect_numbers([by_id[f] for f in known]) if known else set()
        v = check_report(h, allowed)
        checked.append({
            "hypothesis": h,
            "facts": [by_id[f] for f in known],
            "unknown_fact_ids": unknown,
            "verification": v,
            "grounded": bool(known) and not unknown and not v["unverified"],
        })
    return {"facts": facts, "hypotheses": checked, "prompt": system + "\n\n" + user}
