"""Функція 4. Пояснення аномалій (просідання / зльоту метрики).

decompose_change рахує в pandas, скільки кожен сегмент кожного розрізу дав у загальну
зміну метрики між двома періодами. LLM отримує тільки цей розклад і формулює причини.
"""
from __future__ import annotations

import pandas as pd

from . import prompts
from .schemas import AnomalyExplanation
from .utils import r, to_json
from .verify import check_report, collect_numbers


def _period_mask(dates: pd.Series, start, end) -> pd.Series:
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    return (dates >= start) & (dates <= end)


def _agg(frame: pd.DataFrame, metric: str | None) -> float:
    return float(len(frame)) if metric is None else float(frame[metric].sum())


def daily_series(df: pd.DataFrame, date_col: str, metric: str | None) -> pd.Series:
    d = pd.to_datetime(df[date_col], errors="coerce").dt.normalize()
    if metric is None:
        return d.value_counts().sort_index()
    return df.groupby(d)[metric].sum().sort_index()


def decompose_change(df: pd.DataFrame, date_col: str, metric: str | None,
                     base: tuple, current: tuple, dims: list[str],
                     per_day: bool = True, top_k: int = 6) -> dict:
    """metric=None означає «кількість рядків». per_day — нормуємо на довжину періоду."""
    if df.empty:
        raise ValueError("Датасет порожній.")
    dates = pd.to_datetime(df[date_col], errors="coerce").dt.normalize()
    mb, mc = _period_mask(dates, *base), _period_mask(dates, *current)
    if mb.sum() == 0 or mc.sum() == 0:
        raise ValueError("В одному з періодів немає жодного рядка — перевір дати.")
    nb = (pd.Timestamp(base[1]) - pd.Timestamp(base[0])).days + 1
    nc = (pd.Timestamp(current[1]) - pd.Timestamp(current[0])).days + 1
    kb, kc = (nb, nc) if per_day else (1, 1)

    total_b = _agg(df[mb], metric) / kb
    total_c = _agg(df[mc], metric) / kc
    delta = total_c - total_b
    metric_name = "кількість рядків" if metric is None else f"сума {metric}"
    result = {
        "metric": metric_name + (" за день (середнє)" if per_day else ""),
        "base_period": f"{base[0]} — {base[1]} ({nb} дн.)",
        "current_period": f"{current[0]} — {current[1]} ({nc} дн.)",
        "base_value": r(total_b),
        "current_value": r(total_c),
        "change_abs": r(delta),
        "change_pct": r((total_c / total_b - 1) * 100, 3) if total_b else None,
        "dimensions": [],
    }
    if abs(delta) < 1e-12:
        result["note"] = "Метрика не змінилась."
        return result

    for d in dims:
        seg_b = df[mb].groupby(df.loc[mb, d].astype("string").fillna("(пропуск)"))
        seg_c = df[mc].groupby(df.loc[mc, d].astype("string").fillna("(пропуск)"))
        vb = (seg_b.size() if metric is None else seg_b[metric].sum()) / kb
        vc = (seg_c.size() if metric is None else seg_c[metric].sum()) / kc
        t = pd.concat([vb.rename("base"), vc.rename("current")], axis=1).fillna(0)
        t["delta"] = t["current"] - t["base"]
        t["contribution_pct"] = t["delta"] / delta * 100
        t["segment_change_pct"] = (t["current"] / t["base"].where(t["base"] != 0) - 1) * 100
        t["base_share_pct"] = t["base"] / t["base"].sum() * 100
        t = t.reindex(t["delta"].abs().sort_values(ascending=False).index)
        top = t.head(top_k)
        # Внесок сегмента порівнюємо з його часткою в базовому періоді: якщо mobile — 96% бази
        # і дав 96% падіння, це не «причина», а просто розмір. Пояснювальна сила розрізу —
        # наскільки розподіл внеску відрізняється від розподілу бази (0 = падіння рівномірне).
        explain_power = (t["contribution_pct"] - t["base_share_pct"]).abs().sum() / 2
        result["dimensions"].append({
            "dimension": d,
            "segments_total": int(len(t)),
            "explanatory_power_pct": r(explain_power, 3),
            "segments": [
                {"segment": str(idx), "base": r(row["base"]), "current": r(row["current"]),
                 "delta": r(row["delta"]), "contribution_pct": r(row["contribution_pct"], 3),
                 "base_share_pct": r(row["base_share_pct"], 3),
                 "segment_change_pct": r(row["segment_change_pct"], 3)}
                for idx, row in top.iterrows()
            ],
        })
    if result["dimensions"]:
        best = max(result["dimensions"], key=lambda x: x["explanatory_power_pct"] or 0)
        result["best_explaining_dimension"] = best["dimension"]
    return result


def explain_anomaly(df: pd.DataFrame, llm, date_col: str, metric: str | None, base: tuple,
                    current: tuple, dims: list[str], name: str = "dataset",
                    per_day: bool = True) -> dict:
    facts = decompose_change(df, date_col, metric, base, current, dims, per_day)
    if facts.get("note"):
        return {"facts": facts, "report": None, "verification": None, "prompt": ""}
    user = prompts.ANOMALY_USER.format(name=name, metric=facts["metric"], base=facts["base_period"],
                                       current=facts["current_period"], facts_json=to_json(facts))
    report: AnomalyExplanation = llm.generate_json(prompts.ANOMALY_SYSTEM, user, AnomalyExplanation)
    return {"facts": facts, "report": report,
            "verification": check_report(report, collect_numbers(facts)), "prompt": user}
