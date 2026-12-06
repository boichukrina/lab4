"""Тести без мережі: замість Gemini — FakeLLM з заздалегідь заданими відповідями.

Запуск: python -m pytest -q
"""
from pathlib import Path

import pandas as pd
import pytest

from analyst.anomaly import decompose_change, explain_anomaly
from analyst.eda import profile_dataframe, run_eda
from analyst.hypotheses import build_facts, suggest_hypotheses
from analyst.llm import FakeLLM
from analyst.nl2pandas import UnsafeCodeError, ask_data, check_code_safety, execute_code
from analyst.summary import executive_summary, kpi_pack
from analyst.verify import check_text, extract_numbers

DATA = Path(__file__).resolve().parents[1] / "data"


@pytest.fixture(scope="module")
def users():
    return pd.read_csv(DATA / "users.csv")


@pytest.fixture(scope="module")
def payments():
    return pd.read_csv(DATA / "payments.csv")


@pytest.fixture(scope="module")
def daily():
    return pd.read_csv(DATA / "daily_sessions.csv")


# ---------------- перевірка чисел ----------------
def test_numbers_and_dates():
    found = [v for _, v in extract_numbers("Виручка $93 750 за 05.04–11.05, ARPPU 12,05, n=1 260")]
    assert found == [93750, 12.05, 1260]


def test_hallucinated_number_is_flagged():
    checks = check_text("android 12.1% проти 3.8%, а ще 45.5%", {0.1214, 0.03845})
    assert [c.verified for c in checks] == [True, True, False]


# ---------------- EDA ----------------
def test_profile_matches_pandas(payments):
    p = profile_dataframe(payments)
    amount = next(c for c in p["columns_info"] if c["name"] == "amount_usd")
    assert p["rows"] == 11330
    assert amount["min"] == pytest.approx(5.01) and amount["max"] == pytest.approx(19.99)


def test_empty_dataframe_is_rejected():
    with pytest.raises(ValueError):
        profile_dataframe(pd.DataFrame())


def test_eda_flags_invented_number(payments):
    fake = FakeLLM([{
        "dataset_description": "Платежі мобільного застосунку",
        "data_quality_summary": "11330 рядків, пропусків мало",
        "column_notes": [{"column": "amount_usd", "note": "середній чек 8.274"}],
        "issues": [],
        "first_insights": ["середній платіж 4321.5 доларів"],   # вигадане число
        "next_steps": ["перевірити дублікати"],
    }])
    res = run_eda(payments, fake, "payments")
    assert "4321.5" in res["verification"]["unverified"]
    assert "8.274" not in res["verification"]["unverified"]


# ---------------- гіпотези ----------------
def test_facts_reflect_real_data(users):
    facts = build_facts(users)
    android = [f for f in facts if f.get("dimension") == "platform" and f.get("segment") == "android"]
    assert android, "android має бути серед найсильніших відхилень"
    assert all(f["segment_rows"] >= 100 for f in facts if f["type"] == "segment_vs_overall")


def test_hypothesis_grounding(users):
    facts = build_facts(users)
    f = next(x for x in facts if x.get("segment") == "android")
    good = {"title": "Android", "statement": f"Сегмент android: {f['segment_value']} проти {f['overall_value']}",
            "fact_ids": [f["id"]], "why_it_matters": "виручка", "how_to_check": "когорти",
            "priority": "high"}
    bad = {**good, "statement": "Конверсія в Бразилії 77.7%", "fact_ids": ["F999"]}
    res = suggest_hypotheses(users, FakeLLM([{"hypotheses": [good, bad]}]), n=2)
    assert res["hypotheses"][0]["grounded"] is True
    assert res["hypotheses"][1]["grounded"] is False
    assert res["hypotheses"][1]["unknown_fact_ids"] == ["F999"]


# ---------------- NL -> pandas ----------------
def test_generated_code_runs(payments):
    code = "result = df.groupby('country')['amount_usd'].sum().sort_values(ascending=False).head(3).reset_index()"
    fake = FakeLLM([{"can_answer": True, "code": code, "explanation": "сума по країнах"}])
    res = ask_data(payments, "топ-3 країни за виручкою", fake)
    assert list(res["result"]["country"]) == ["Ukraine", "United States of America", "South Africa"]
    assert res["result"]["amount_usd"].iloc[0] == pytest.approx(22954.52, abs=0.01)


@pytest.mark.parametrize("code", [
    "import os\nresult = os.listdir('.')",
    "result = open('secret.txt').read()",
    "result = df.to_csv('out.csv')",
    "result = pd.read_csv('other.csv')",
    "result = df.__class__.__mro__",
    "result = eval('1+1')",
    "while True:\n    pass\nresult = 1",
    "x = 1",  # немає result
])
def test_unsafe_code_is_blocked(code):
    with pytest.raises(UnsafeCodeError):
        check_code_safety(code)


def test_self_repair_after_error(payments):
    broken = {"can_answer": True, "code": "result = df['no_such_column'].sum()"}
    fixed = {"can_answer": True, "code": "result = df['amount_usd'].sum()"}
    fake = FakeLLM([broken, fixed])
    res = ask_data(payments, "загальна виручка", fake)
    assert res["error"] is None and fake.calls == 2
    assert res["result"] == pytest.approx(93749.58, abs=0.01)


def test_nonsense_question_is_refused(payments):
    fake = FakeLLM([{"can_answer": False, "reason_if_cannot": "Питання не про дані"}])
    res = ask_data(payments, "яка погода в Києві?", fake)
    assert res["result"] is None and res["answer"].can_answer is False


def test_empty_question():
    with pytest.raises(ValueError):
        ask_data(pd.DataFrame({"a": [1]}), "   ", FakeLLM([]))


def test_execute_does_not_modify_original(payments):
    before = payments.shape
    execute_code("df.drop(columns=['country'], inplace=True)\nresult = df.shape", payments)
    assert payments.shape == before


# ---------------- аномалії ----------------
def test_decomposition_sums_to_100(daily):
    res = decompose_change(daily, "session_date", "active_users",
                           ("2024-04-22", "2024-04-28"), ("2024-05-05", "2024-05-11"), ["platform"])
    total = sum(s["contribution_pct"] for s in res["dimensions"][0]["segments"])
    assert total == pytest.approx(100, abs=0.5)
    assert res["change_pct"] < -50  # реальне падіння DAU у травні


def test_country_explains_drop_better_than_platform(daily):
    res = decompose_change(daily, "session_date", "active_users",
                           ("2024-04-22", "2024-04-28"), ("2024-05-05", "2024-05-11"),
                           ["platform", "country"])
    assert res["best_explaining_dimension"] == "country"


def test_empty_period_is_rejected(daily):
    with pytest.raises(ValueError):
        decompose_change(daily, "session_date", None, ("2020-01-01", "2020-01-07"),
                         ("2024-05-05", "2024-05-11"), ["platform"])


def test_explain_anomaly_end_to_end(daily):
    fake = FakeLLM([{"summary": "DAU впав на 58.6%", "main_drivers": [
        {"dimension": "country", "segment": "Ukraine", "contribution_pct": 29.3, "comment": "-79.5%"}],
        "hypotheses": ["зміна трекінгу"], "next_checks": ["перевірити релізи"]}])
    res = explain_anomaly(daily, fake, "session_date", "active_users", ("2024-04-22", "2024-04-28"),
                          ("2024-05-05", "2024-05-11"), ["country"])
    assert res["verification"]["unverified"] == []


# ---------------- executive summary ----------------
def test_kpi_pack_and_summary(payments):
    k = kpi_pack(payments, "pay_date", [("sum", "amount_usd"), ("nunique", "user_id")],
                 current=("2024-04-29", "2024-05-05"))
    assert k["previous_period"] == "2024-04-22 — 2024-04-28"
    rev = k["metrics"][0]
    assert rev["current"] == pytest.approx(28443.4, abs=1)
    fake = FakeLLM([{"headline": f"Виручка {rev['current']}", "what_happened": ["росте"],
                     "why_it_matters": "гроші", "next_steps": ["продовжити"]}])
    res = executive_summary(k, fake)
    assert res["verification"]["unverified"] == []


def test_day_month_words_are_not_numbers():
    from analyst.verify import extract_numbers
    vals = [v for _, v in extract_numbers("19 квітня зафіксовано 23 265 сесій; 01, 03 та 05 травня — 6200")]
    assert 19 not in vals and 23265 in vals and 6200 in vals
