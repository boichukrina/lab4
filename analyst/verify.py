"""Програмна перевірка чисел у текстах LLM (захист від галюцинацій).

Ідея: усі числа, які модель пише в тексті, мають бути в даних, що ми їй передали
(з урахуванням округлення і перетворення частки у відсотки). Числа, яких там немає,
позначаються як «неперевірені» — аналітик бачить, кому довіряти.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass

# Дати прибираємо до пошуку чисел, щоб «29.04» чи «2024-04-05» не сприймались як числа
_DATE_PATTERNS = [
    r"\b\d{4}-\d{2}-\d{2}(?:[ T]\d{2}:\d{2}(?::\d{2})?)?\b",
    r"\b\d{1,2}\.\d{1,2}\.\d{2,4}\b",
    r"\b\d{1,2}\.\d{2}(?=\s*[–-]\s*\d{1,2}\.\d{2})",   # 05.04–11.05
    r"(?<=[–-])\s*\d{1,2}\.\d{2}\b",
    r"\b\d{1,2}\.(?:0[1-9]|1[0-2])\b(?!\d)(?=[^%\d]|$)",  # 29.04 (день.місяць)
    # «19 квітня», «01, 03 та 05 травня», «1–5 травня» — день місяця словами
    r"\b\d{1,2}(?:\s*(?:,|та|і|–|-)\s*\d{1,2})*\s+(?:січня|лютого|березня|квітня|травня|червня|липня|"
    r"серпня|вересня|жовтня|листопада|грудня)",
]
_NUM = re.compile(
    r"(?<![\w.])[-−]?\d{1,3}(?:[   ]\d{3})+(?:[.,]\d+)?(?![\d])"  # 1 234 567,8
    r"|(?<![\w.])[-−]?\d+(?:[.,]\d+)?(?![\d])"
)


@dataclass
class NumberCheck:
    text: str
    value: float
    verified: bool


def _parse(token: str) -> float:
    t = token.replace(" ", " ").replace(" ", " ").replace("−", "-")
    t = t.replace(" ", "")
    if "," in t and "." not in t:
        # 1,234 -> тисячі; 12,05 -> десятковий дріб
        head, tail = t.rsplit(",", 1)
        t = head.replace(",", "") + ("" if len(tail) == 3 and head.lstrip("-").isdigit() and len(head.lstrip("-")) <= 3 else ".") + tail
    else:
        t = t.replace(",", "")
    return float(t)


def _decimals(token: str) -> int:
    m = re.search(r"[.,](\d+)$", token.replace(" ", ""))
    if not m or (len(m.group(1)) == 3 and "," in token and "." not in token):
        return 0
    return len(m.group(1))


def extract_numbers(text: str) -> list[tuple[str, float]]:
    clean = text
    for pat in _DATE_PATTERNS:
        clean = re.sub(pat, " ", clean)
    out = []
    for m in _NUM.finditer(clean):
        tok = m.group(0).strip()
        try:
            out.append((tok, _parse(tok)))
        except ValueError:
            continue
    return out


def collect_numbers(obj, acc: set | None = None) -> set[float]:
    """Збирає всі числа з довільної JSON-структури (у т.ч. з рядків усередині)."""
    acc = set() if acc is None else acc
    if isinstance(obj, bool) or obj is None:
        return acc
    if isinstance(obj, (int, float)):
        if math.isfinite(obj):
            acc.add(float(obj))
    elif isinstance(obj, str):
        for _, v in extract_numbers(obj):
            acc.add(v)
    elif isinstance(obj, dict):
        for k, v in obj.items():
            collect_numbers(k, acc)
            collect_numbers(v, acc)
    elif isinstance(obj, (list, tuple, set)):
        for v in obj:
            collect_numbers(v, acc)
    return acc


def _matches(x: float, token: str, allowed: set[float]) -> bool:
    d = _decimals(token)
    for v in allowed:
        cands = [v, v * 100]  # частка 0.121 у тексті може бути «12.1%»
        if 0 < v < 1:
            cands.append((1 - v) * 100)  # «69.1% нових» ↔ «30.9% старих»
        elif 0 < v < 100:
            cands.append(100 - v)
        for cand in cands:
            tol = max(0.015 * abs(cand), 0.5 * 10 ** (-d) + 1e-9)
            if abs(abs(x) - abs(cand)) <= tol:
                return True
    return False


def check_text(text: str, allowed: set[float], ignore_small_ints: int = 10) -> list[NumberCheck]:
    """Перевіряє кожне число в тексті. Малі цілі (номери пунктів, «5 гіпотез») і роки не перевіряються."""
    results = []
    for tok, val in extract_numbers(text):
        if float(val).is_integer() and (abs(val) <= ignore_small_ints or 1990 <= val <= 2100):
            continue
        results.append(NumberCheck(tok, val, _matches(val, tok, allowed)))
    return results


def check_report(report, allowed: set[float]) -> dict:
    """Перевіряє всі рядки в pydantic-звіті. Повертає зведення для інтерфейсу."""
    data = report.model_dump() if hasattr(report, "model_dump") else report
    texts: list[str] = []

    def walk(o):
        if isinstance(o, str):
            texts.append(o)
        elif isinstance(o, dict):
            for k, v in o.items():
                if k not in ("fact_ids", "column", "dimension", "segment", "code"):
                    walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)
        elif isinstance(o, (int, float)) and not isinstance(o, bool):
            texts.append(str(o))

    walk(data)
    checks = [c for t in texts for c in check_text(t, allowed)]
    unverified = [c.text for c in checks if not c.verified]
    return {
        "total": len(checks),
        "verified": len(checks) - len(unverified),
        "unverified": unverified,
    }
