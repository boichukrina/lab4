"""Функція 3. Питання природною мовою → код pandas → результат.

LLM лише пише код. Код:
  1) показується аналітику повністю;
  2) проходить статичну перевірку безпеки (AST): без імпортів, файлів, eval/exec, dunder-атрибутів;
  3) виконується в ізольованому просторі імен, де є тільки df (копія), pd, np;
  4) якщо падає — помилка повертається моделі для одного виправлення (self-repair).
"""
from __future__ import annotations

import ast
import threading

import numpy as np
import pandas as pd

from . import prompts
from .schemas import PandasCode
from .utils import detect_date_columns, r

FORBIDDEN_CALLS = {"eval", "exec", "compile", "open", "__import__", "globals", "locals", "vars",
                   "getattr", "setattr", "delattr", "input", "exit", "quit", "help", "breakpoint",
                   "memoryview", "dir", "type", "super", "object", "classmethod", "staticmethod"}
FORBIDDEN_ATTRS = {"to_csv", "to_excel", "to_pickle", "to_parquet", "to_json", "to_sql", "to_hdf",
                   "to_feather", "to_clipboard", "to_html", "to_latex", "to_markdown", "to_xml",
                   "to_stata", "to_orc", "system", "popen", "remove", "unlink", "rmdir", "load",
                   "save", "savetxt", "loadtxt", "fromfile", "tofile", "memmap", "ctypeslib", "lib", "io",
                   "os", "sys", "subprocess", "builtins"}
SAFE_BUILTINS = {n: __builtins__[n] if isinstance(__builtins__, dict) else getattr(__builtins__, n)
                 for n in ["len", "range", "min", "max", "sum", "sorted", "round", "abs", "list",
                           "dict", "set", "tuple", "str", "int", "float", "bool", "enumerate", "zip",
                           "any", "all", "map", "filter", "reversed", "isinstance", "print"]}


class UnsafeCodeError(ValueError):
    pass


def check_code_safety(code: str) -> None:
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        raise UnsafeCodeError(f"Синтаксична помилка в коді: {e}") from e
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            raise UnsafeCodeError("Імпорти заборонені (pd і np вже доступні).")
        if isinstance(node, (ast.Global, ast.Nonlocal, ast.While, ast.AsyncFunctionDef, ast.ClassDef)):
            raise UnsafeCodeError(f"Конструкція {type(node).__name__} заборонена.")
        if isinstance(node, ast.Attribute):
            if node.attr.startswith("_"):
                raise UnsafeCodeError(f"Доступ до службового атрибута «{node.attr}» заборонений.")
            if node.attr in FORBIDDEN_ATTRS or node.attr.startswith("read_"):
                raise UnsafeCodeError(f"Операція «{node.attr}» заборонена (читання/запис файлів).")
        if isinstance(node, ast.Name) and (node.id in FORBIDDEN_CALLS or node.id.startswith("__")):
            raise UnsafeCodeError(f"Виклик «{node.id}» заборонений.")
    if "result" not in {t.id for n in ast.walk(tree) if isinstance(n, (ast.Assign, ast.AugAssign, ast.AnnAssign))
                        for t in (n.targets if isinstance(n, ast.Assign) else [n.target])
                        if isinstance(t, ast.Name)}:
        raise UnsafeCodeError("Код не записує відповідь у змінну result.")


def execute_code(code: str, df: pd.DataFrame, timeout: float = 20.0):
    check_code_safety(code)
    env = {"__builtins__": SAFE_BUILTINS, "df": df.copy(), "pd": pd, "np": np}
    box: dict = {}

    def run():
        try:
            exec(compile(code, "<llm_code>", "exec"), env)  # noqa: S102 — код пройшов AST-перевірку
            box["result"] = env.get("result")
        except Exception as e:  # повертаємо помилку для self-repair
            box["error"] = f"{type(e).__name__}: {e}"

    th = threading.Thread(target=run, daemon=True)
    th.start()
    th.join(timeout)
    if th.is_alive():
        raise TimeoutError(f"Код виконувався довше {timeout:.0f} с — спрости запит.")
    if "error" in box:
        raise RuntimeError(box["error"])
    return box.get("result")


def describe_schema(df: pd.DataFrame, sample_rows: int = 3) -> str:
    date_cols = set(detect_date_columns(df))
    lines = [f"Рядків: {len(df):,}. Колонки:"]
    for c in df.columns:
        s = df[c]
        kind = "дата (рядок, формат YYYY-MM-DD)" if c in date_cols else str(s.dtype)
        nun = s.nunique(dropna=True)
        extra = ""
        if c not in date_cols and nun <= 12 and not pd.api.types.is_float_dtype(s):
            extra = f"; значення: {sorted(map(str, s.dropna().unique()))}"
        elif c in date_cols:
            extra = f"; від {s.min()} до {s.max()}"
        elif pd.api.types.is_numeric_dtype(s):
            extra = f"; min {r(s.min())}, max {r(s.max())}"
        else:
            extra = f"; {nun} унікальних, напр. {list(map(str, s.dropna().unique()[:5]))}"
        lines.append(f"- {c}: {kind}, пропусків {int(s.isna().sum())}{extra}")
    lines.append("\nПерші рядки:\n" + df.head(sample_rows).to_string(max_cols=30))
    return "\n".join(lines)


def ask_data(df: pd.DataFrame, question: str, llm, max_repairs: int = 1) -> dict:
    question = (question or "").strip()
    if not question:
        raise ValueError("Введи питання.")
    if df.empty:
        raise ValueError("Датасет порожній.")
    schema = describe_schema(df)
    user = prompts.NL2PANDAS_USER.format(schema=schema, question=question)
    answer: PandasCode = llm.generate_json(prompts.NL2PANDAS_SYSTEM, user, PandasCode)
    attempts = [answer]
    if not answer.can_answer or not answer.code.strip():
        return {"answer": answer, "result": None, "error": None, "attempts": attempts, "prompt": user}

    error = None
    for i in range(max_repairs + 1):
        try:
            result = execute_code(answer.code, df)
            if isinstance(result, pd.Series):
                result = result.reset_index() if result.index.name or not isinstance(result.index, pd.RangeIndex) \
                    else result.to_frame()
            return {"answer": answer, "result": result, "error": None, "attempts": attempts, "prompt": user}
        except UnsafeCodeError as e:
            # небезпечний код не виправляємо автоматично — показуємо аналітику
            return {"answer": answer, "result": None, "error": f"Код заблоковано: {e}",
                    "attempts": attempts, "prompt": user}
        except (RuntimeError, TimeoutError) as e:
            error = str(e)
            if i == max_repairs:
                break
            repair = user + "\n\n" + prompts.NL2PANDAS_REPAIR.format(code=answer.code, error=error)
            answer = llm.generate_json(prompts.NL2PANDAS_SYSTEM, repair, PandasCode)
            attempts.append(answer)
            if not answer.can_answer:
                break
    return {"answer": answer, "result": None, "error": error, "attempts": attempts, "prompt": user}
