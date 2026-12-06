"""Функція 5. Executive summary.

kpi_pack рахує набір метрик за два періоди (поточний і попередній такої ж довжини).
LLM перетворює їх на короткий бізнес-текст для стейкхолдера.
"""
from __future__ import annotations

import pandas as pd

from . import prompts
from .schemas import ExecutiveSummary
from .utils import as_numeric, r, to_json
from .verify import check_report, collect_numbers

AGG_LABELS = {"sum": "сума", "mean": "середнє", "count": "кількість рядків", "nunique": "унікальних"}


def kpi_pack(df: pd.DataFrame, date_col: str, metrics: list[tuple[str, str | None]],
             current: tuple, previous: tuple | None = None) -> dict:
    """metrics: [(агрегація, колонка)], напр. [("sum","revenue_usd"), ("count", None), ("nunique","user_id")]."""
    if df.empty:
        raise ValueError("Датасет порожній.")
    dates = pd.to_datetime(df[date_col], errors="coerce").dt.normalize()
    cs, ce = pd.Timestamp(current[0]), pd.Timestamp(current[1])
    if previous is None:
        length = ce - cs
        previous = (cs - length - pd.Timedelta(days=1), cs - pd.Timedelta(days=1))
    ps, pe = pd.Timestamp(previous[0]), pd.Timestamp(previous[1])
    cur = df[(dates >= cs) & (dates <= ce)]
    prev = df[(dates >= ps) & (dates <= pe)]
    if cur.empty:
        raise ValueError("У поточному періоді немає даних.")

    def calc(frame: pd.DataFrame, agg: str, col: str | None) -> float:
        if agg == "count" or col is None:
            return float(len(frame))
        if agg == "nunique":
            return float(frame[col].nunique())
        s = as_numeric(frame[col])
        return float(s.sum() if agg == "sum" else s.mean())

    out = []
    for agg, col in metrics:
        c, p = calc(cur, agg, col), calc(prev, agg, col) if not prev.empty else None
        out.append({
            "metric": f"{AGG_LABELS.get(agg, agg)} {col or ''}".strip(),
            "current": r(c),
            "previous": r(p) if p is not None else None,
            "change_pct": r((c / p - 1) * 100, 3) if p else None,
        })
    return {
        "date_column": date_col,
        "current_period": f"{cs.date()} — {ce.date()}",
        "previous_period": f"{ps.date()} — {pe.date()}",
        "metrics": out,
    }


def executive_summary(metrics: dict, llm, audience: str = "CEO", context: str = "") -> dict:
    if not metrics:
        raise ValueError("Немає метрик для summary.")
    user = prompts.SUMMARY_USER.format(audience=audience, context=context or "немає",
                                       metrics_json=to_json(metrics))
    report: ExecutiveSummary = llm.generate_json(prompts.SUMMARY_SYSTEM, user, ExecutiveSummary)
    return {"metrics": metrics, "report": report,
            "verification": check_report(report, collect_numbers(metrics)), "prompt": user}
