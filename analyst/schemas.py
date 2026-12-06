"""Pydantic-схеми структурованих відповідей LLM.

Ті самі класи передаються в Gemini як response_schema (JSON mode),
тому модель не може повернути відповідь іншої форми.
"""
from typing import Literal

from pydantic import BaseModel, Field


# ---------- 1. Авто-EDA ----------
class ColumnNote(BaseModel):
    column: str
    note: str = Field(description="Коротка інтерпретація колонки")


class DataIssue(BaseModel):
    severity: Literal["high", "medium", "low"]
    column: str
    issue: str
    evidence: str = Field(description="Цифри з профілю, що підтверджують проблему")


class EDAReport(BaseModel):
    dataset_description: str
    data_quality_summary: str
    column_notes: list[ColumnNote]
    issues: list[DataIssue]
    first_insights: list[str]
    next_steps: list[str]


# ---------- 2. Гіпотези ----------
class Hypothesis(BaseModel):
    title: str
    statement: str = Field(description="Гіпотеза з конкретними цифрами з фактів")
    fact_ids: list[str] = Field(description="ID фактів (F1, F2, ...), на які спирається гіпотеза")
    why_it_matters: str
    how_to_check: str
    priority: Literal["high", "medium", "low"]


class HypothesesReport(BaseModel):
    hypotheses: list[Hypothesis]


# ---------- 3. Питання природною мовою -> Pandas ----------
class PandasCode(BaseModel):
    can_answer: bool = Field(description="false, якщо питання не стосується даних або на нього не можна відповісти")
    reason_if_cannot: str = ""
    code: str = Field(default="", description="Код pandas; фінальний результат у змінній result")
    explanation: str = ""
    assumptions: list[str] = []


# ---------- 4. Пояснення аномалій ----------
class Driver(BaseModel):
    dimension: str
    segment: str
    contribution_pct: float
    comment: str


class AnomalyExplanation(BaseModel):
    summary: str
    main_drivers: list[Driver]
    hypotheses: list[str]
    next_checks: list[str]


# ---------- 5. Executive summary ----------
class ExecutiveSummary(BaseModel):
    headline: str
    what_happened: list[str]
    why_it_matters: str
    next_steps: list[str]
