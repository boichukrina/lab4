"""AI-асистент продуктового аналітика (Streamlit + Gemini).

Запуск:  streamlit run app.py
"""
from __future__ import annotations

import os
from datetime import timedelta
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from dotenv import load_dotenv

from analyst.anomaly import daily_series, decompose_change, explain_anomaly
from analyst.eda import profile_dataframe, run_eda
from analyst.hypotheses import build_facts, suggest_hypotheses
from analyst.llm import DEFAULT_MODEL, GeminiLLM, LLMError
from analyst.nl2pandas import ask_data
from analyst.summary import kpi_pack, executive_summary
from analyst.utils import detect_date_columns, dimension_columns, metric_columns, to_json

load_dotenv(override=True)  # підхоплює зміни в .env без перезапуску
DATA_DIR = Path(__file__).parent / "data"
st.set_page_config(page_title="AI-асистент аналітика", layout="wide")

PRIORITY = {"high": "🔴 високий", "medium": "🟠 середній", "low": "⚪ низький"}
SEVERITY = {"high": "🔴", "medium": "🟠", "low": "⚪"}


# ---------------------------------------------------------------- дані
@st.cache_data(show_spinner="Завантажую дані…")
def load_csv(source) -> pd.DataFrame:
    return pd.read_csv(source)


@st.cache_data(show_spinner="Рахую профіль…")
def cached_profile(df: pd.DataFrame) -> dict:
    return profile_dataframe(df)


@st.cache_data(show_spinner="Шукаю відхилення в сегментах…")
def cached_facts(df: pd.DataFrame) -> list[dict]:
    return build_facts(df)


def verification_badge(v: dict | None, model: str | None = None) -> None:
    if model:
        st.caption(f"Відповідь згенерувала модель `{model}`")
    if not v:
        return
    if v["total"] == 0:
        st.caption("Перевірка цифр: у тексті немає чисел для перевірки.")
    elif not v["unverified"]:
        st.success(f"Перевірка цифр: усі {v['total']} чисел у тексті знайдено в розрахованих даних.", icon="✅")
    else:
        st.warning(
            f"Перевірка цифр: {v['verified']} з {v['total']} чисел підтверджено. "
            f"Не знайдено в даних: {', '.join(v['unverified'])} — перевір їх вручну.", icon="⚠️")


def debug_expanders(prompt: str | None, report) -> None:
    with st.expander("Що отримала модель (промпт із порахованими даними)"):
        st.code(prompt or "—", language="markdown")
    if report is not None:
        with st.expander("Сирий JSON відповіді моделі"):
            st.json(report.model_dump())


# ---------------------------------------------------------------- бічна панель
with st.sidebar:
    st.header("⚙️ Налаштування")
    api_key = st.text_input("Gemini API key", value=os.getenv("GEMINI_API_KEY", ""), type="password",
                            help="Безкоштовний ключ: https://aistudio.google.com/apikey")
    model = st.text_input("Модель", value=st.session_state.get("model", os.getenv("GEMINI_MODEL", DEFAULT_MODEL)))
    st.session_state["model"] = model
    if st.button("Перевірити ключ і моделі", width="stretch"):
        try:
            names = GeminiLLM(api_key, model).list_models()
            st.success(f"Ключ працює. Доступно моделей: {len(names)}")
            st.session_state["models"] = names
        except Exception as e:  # noqa: BLE001
            st.error(f"Не вдалося: {e}")
    if st.session_state.get("models"):
        picked = st.selectbox("Доступні моделі", st.session_state["models"],
                              index=st.session_state["models"].index(model) if model in st.session_state["models"] else 0)
        if picked != model:
            st.session_state["model"] = picked
            st.rerun()

    st.divider()
    st.header("📁 Дані")
    mode = st.radio("Джерело", ["Демо-дані (мобільний застосунок)", "Свій CSV"], label_visibility="collapsed")
    if mode.startswith("Демо"):
        files = sorted(p.name for p in DATA_DIR.glob("*.csv"))
        if not files:
            st.error("Папка data/ порожня — запусти prepare_data.py (див. README).")
            st.stop()
        fname = st.selectbox("Таблиця", files, index=files.index("users.csv") if "users.csv" in files else 0, help="users — 1 рядок на користувача; payments — платежі; "
                                                    "daily_sessions — сесії по днях і сегментах")
        df = load_csv(DATA_DIR / fname)
        dataset_name = fname
    else:
        up = st.file_uploader("CSV-файл", type="csv")
        if up is None:
            st.info("Завантаж CSV, щоб почати.")
            st.stop()
        try:
            df = load_csv(up)
        except Exception as e:  # noqa: BLE001
            st.error(f"Не вдалося прочитати CSV: {e}")
            st.stop()
        dataset_name = up.name
    st.caption(f"**{dataset_name}**: {len(df):,} рядків × {df.shape[1]} колонок")


def get_llm() -> GeminiLLM | None:
    if not api_key:
        st.info("Для AI-інтерпретації додай Gemini API key у бічній панелі. "
                "Розрахунки pandas нижче працюють і без ключа.", icon="🔑")
        return None
    return GeminiLLM(api_key, st.session_state["model"])


st.title("🤖 AI-асистент продуктового аналітика")
st.caption("Pandas рахує всі числа, Gemini пише інтерпретацію. Кожна цифра в тексті моделі "
           "автоматично звіряється з порахованими даними.")
if df.empty:
    st.error("Датасет порожній — немає що аналізувати.")
    st.stop()

tabs = st.tabs(["📊 Авто-EDA", "💡 Гіпотези", "💬 Питання до даних", "🔍 Пояснення аномалій",
                "📝 Executive summary"])
date_cols = detect_date_columns(df)
dims_all = dimension_columns(df)
metrics_all = metric_columns(df)

# ================================================================= 1. EDA
with tabs[0]:
    st.subheader("Автоматичний EDA")
    profile = cached_profile(df)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Рядків", f"{profile['rows']:,}")
    c2.metric("Колонок", profile["columns"])
    c3.metric("Дублікатів рядків", f"{profile['duplicate_rows']:,}")
    c4.metric("Колонок з пропусками", sum(1 for c in profile["columns_info"] if c["missing"] > 0))

    cols_df = pd.DataFrame([{
        "колонка": c["name"], "тип": c.get("kind", c["dtype"]), "пропуски, %": c["missing_pct"],
        "унікальних": c["unique"],
        "деталі": ", ".join(f"{k}={v}" for k, v in c.items()
                            if k in ("min", "median", "max", "top1_share_pct", "true_share_pct", "outliers_3iqr"))
    } for c in profile["columns_info"]])
    left, right = st.columns([3, 2])
    left.dataframe(cols_df, hide_index=True, width="stretch")
    miss = cols_df[cols_df["пропуски, %"] > 0]
    if len(miss):
        right.plotly_chart(px.bar(miss, x="пропуски, %", y="колонка", orientation="h",
                                  title="Пропуски по колонках"), width="stretch")
    num_cols = [c["name"] for c in profile["columns_info"] if c.get("kind") == "numeric"]
    if num_cols:
        col = st.selectbox("Розподіл колонки", num_cols)
        clip = df[col].quantile(0.99)
        st.plotly_chart(px.histogram(df[df[col] <= clip], x=col, nbins=50,
                                     title=f"Розподіл {col} (без верхнього 1%)"), width="stretch")

    if st.button("🧠 Згенерувати AI-звіт про дані", type="primary"):
        llm = get_llm()
        if llm:
            try:
                with st.spinner("Gemini аналізує профіль…"):
                    st.session_state["eda"] = run_eda(df, llm, dataset_name)
                    st.session_state["eda"]["model"] = llm.used_model
                    st.session_state["eda_for"] = dataset_name
            except LLMError as e:
                st.error(str(e))
    res = st.session_state.get("eda") if st.session_state.get("eda_for") == dataset_name else None
    if res:
        rep = res["report"]
        st.markdown(f"**Що це за дані.** {rep.dataset_description}")
        st.markdown(f"**Якість даних.** {rep.data_quality_summary}")
        if rep.issues:
            st.markdown("**Проблеми якості**")
            st.dataframe(pd.DataFrame([{"": SEVERITY[i.severity], "колонка": i.column, "проблема": i.issue,
                                        "доказ": i.evidence} for i in rep.issues]),
                         hide_index=True, width="stretch")
        a, b = st.columns(2)
        a.markdown("**Перші інсайти**\n" + "\n".join(f"- {x}" for x in rep.first_insights))
        b.markdown("**Наступні кроки**\n" + "\n".join(f"- {x}" for x in rep.next_steps))
        with st.expander("Нотатки по колонках"):
            for n in rep.column_notes:
                st.markdown(f"- **{n.column}**: {n.note}")
        verification_badge(res["verification"], res.get("model"))
        debug_expanders(res["prompt"], rep)

# ================================================================= 2. Гіпотези
with tabs[1]:
    st.subheader("Генерація гіпотез")
    st.caption("Pandas перебирає всі розрізи й знаходить найсильніші відхилення (факти F1, F2…). "
               "Модель може посилатись лише на ці факти; гіпотези без підтвердження позначаються.")
    try:
        facts = cached_facts(df)
    except ValueError as e:
        st.error(str(e))
        facts = []
    with st.expander(f"Факти, знайдені в даних ({len(facts)})"):
        st.dataframe(pd.DataFrame(facts), hide_index=True, width="stretch")
    ctx = st.text_area("Контекст (необов'язково)", placeholder="Напр.: нас цікавить монетизація; 19.04 змінили трекінг сесій")
    n_h = st.slider("Скільки гіпотез", 5, 10, 7)
    if st.button("💡 Запропонувати гіпотези", type="primary", disabled=not facts):
        llm = get_llm()
        if llm:
            try:
                with st.spinner("Gemini формулює гіпотези…"):
                    st.session_state["hyp"] = suggest_hypotheses(df, llm, dataset_name, ctx, n_h)
                    st.session_state["hyp"]["model"] = llm.used_model
                    st.session_state["hyp_for"] = dataset_name
            except (LLMError, ValueError) as e:
                st.error(str(e))
    res = st.session_state.get("hyp") if st.session_state.get("hyp_for") == dataset_name else None
    if res:
        grounded = sum(h["grounded"] for h in res["hypotheses"])
        st.markdown(f"**{grounded} з {len(res['hypotheses'])}** гіпотез повністю підтверджені цифрами з фактів.")
        if res.get("model"):
            st.caption(f"Відповідь згенерувала модель `{res['model']}`")
        for i, h in enumerate(res["hypotheses"], 1):
            hyp = h["hypothesis"]
            mark = "✅" if h["grounded"] else "⚠️"
            with st.container(border=True):
                st.markdown(f"#### {mark} {i}. {hyp.title}")
                st.markdown(hyp.statement)
                st.markdown(f"**Чому важливо:** {hyp.why_it_matters}  \n**Як перевірити:** {hyp.how_to_check}  \n"
                            f"**Пріоритет:** {PRIORITY[hyp.priority]} · **Факти:** {', '.join(hyp.fact_ids) or '—'}")
                if h["unknown_fact_ids"]:
                    st.warning(f"Модель послалась на неіснуючі факти: {', '.join(h['unknown_fact_ids'])}")
                if h["verification"]["unverified"]:
                    st.warning(f"Числа, яких немає в цитованих фактах: {', '.join(h['verification']['unverified'])}")
                with st.expander("Факти, на які посилається гіпотеза"):
                    st.dataframe(pd.DataFrame(h["facts"]), hide_index=True)
        with st.expander("Що отримала модель (промпт)"):
            st.code(res["prompt"], language="markdown")

# ================================================================= 3. NL -> pandas
with tabs[2]:
    st.subheader("Питання до даних природною мовою")
    st.caption("Модель пише код pandas → код проходить перевірку безпеки → виконується на копії даних. "
               "Якщо код падає, помилка повертається моделі для одного виправлення.")
    examples = {
        "users.csv": ["Топ-10 країн за виручкою", "Конверсія в платника по платформах",
                      "Порівняй групи A/B тесту за конверсією та ARPU", "Скільки нових користувачів реєструвалось щотижня?"],
        "payments.csv": ["Топ-5 країн за виручкою", "Середній чек premium vs vip по платформах",
                         "Виручка по днях тижня"],
        "daily_sessions.csv": ["Середній DAU по тижнях", "Яка країна найбільше впала в DAU у травні порівняно з квітнем?"],
    }.get(dataset_name, ["Скільки рядків і колонок у даних?"])
    ex_cols = st.columns(len(examples))
    for col, ex in zip(ex_cols, examples):
        if col.button(ex, width="stretch"):
            st.session_state["question"] = ex
    question = st.text_input("Питання", key="question", placeholder="Напр.: покажи топ-10 країн за виручкою")
    if st.button("▶️ Відповісти", type="primary"):
        llm = get_llm()
        if llm:
            try:
                with st.spinner("Gemini пише код…"):
                    res = ask_data(df, question, llm)
                    res["model"] = llm.used_model
                st.session_state.setdefault("history", []).insert(0, (dataset_name, question, res))
            except (LLMError, ValueError) as e:
                st.error(str(e))
    for i, (ds, q, res) in enumerate(st.session_state.get("history", [])[:5]):
        if ds != dataset_name:
            continue
        with st.container(border=True):
            st.markdown(f"**❓ {q}**")
            ans = res["answer"]
            if not ans.can_answer:
                st.info(f"Асистент не відповідає на це питання: {ans.reason_if_cannot}")
                continue
            if len(res["attempts"]) > 1:
                st.caption(f"Код виправлено автоматично після помилки (спроб: {len(res['attempts'])}).")
            st.code(ans.code, language="python")
            st.markdown(f"**Логіка:** {ans.explanation}")
            if ans.assumptions:
                st.markdown("**Припущення:** " + "; ".join(ans.assumptions))
            if res["error"]:
                st.error(res["error"])
            elif isinstance(res["result"], pd.DataFrame):
                out = res["result"]
                st.dataframe(out, hide_index=True, width="stretch")
                num = out.select_dtypes("number").columns
                cat = [c for c in out.columns if c not in num]
                if 1 < len(out) <= 40 and len(num) >= 1 and len(cat) >= 1:
                    st.plotly_chart(px.bar(out, x=cat[0], y=num[-1]), width="stretch", key=f"nl{i}")
            else:
                st.metric("Результат", f"{res['result']:,.2f}" if isinstance(res["result"], float) else str(res["result"]))

# ================================================================= 4. Аномалії
with tabs[3]:
    st.subheader("Пояснення аномалій")
    if not date_cols:
        st.warning("У датасеті немає колонки з датою — цей аналіз недоступний.")
    else:
        c1, c2, c3 = st.columns(3)
        dcol = c1.selectbox("Колонка дати", date_cols)
        metric_opts = ["(кількість рядків)"] + [m for m in metrics_all if pd.api.types.is_numeric_dtype(df[m])]
        default_metric = metric_opts.index("active_users") if "active_users" in metric_opts else 0
        mcol = c2.selectbox("Метрика (сума)", metric_opts, index=default_metric)
        metric = None if mcol.startswith("(") else mcol
        per_day = c3.checkbox("Нормувати на день", True, help="Порівнювати середнє за день, якщо періоди різної довжини")

        series = daily_series(df, dcol, metric)
        dmin, dmax = series.index.min().date(), series.index.max().date()
        default_cur = (max(dmin, dmax - timedelta(days=6)), dmax)
        default_base = (max(dmin, dmax - timedelta(days=13)), max(dmin, dmax - timedelta(days=7)))
        b1, b2 = st.columns(2)
        base = b1.date_input("Базовий період", default_base, min_value=dmin, max_value=dmax)
        cur = b2.date_input("Період з аномалією", default_cur, min_value=dmin, max_value=dmax)
        dims = st.multiselect("Розрізи", dims_all, default=[d for d in dims_all if not d.startswith("is_")][:4])

        fig = go.Figure(go.Scatter(x=series.index, y=series.values, mode="lines", name=mcol))
        if len(base) == 2 and len(cur) == 2:
            fig.add_vrect(x0=base[0], x1=base[1], fillcolor="gray", opacity=0.15, line_width=0,
                          annotation_text="база")
            fig.add_vrect(x0=cur[0], x1=cur[1], fillcolor="orange", opacity=0.2, line_width=0,
                          annotation_text="аномалія")
        fig.update_layout(title=f"{mcol} по днях", height=320, margin=dict(t=40, b=10))
        # показуємо останні 60 днів: у users є «хвіст» реєстрацій з 2013 року
        fig.update_xaxes(range=[max(dmin, dmax - timedelta(days=60)), dmax + timedelta(days=1)])
        st.plotly_chart(fig, width="stretch")

        if len(base) == 2 and len(cur) == 2 and dims:
            try:
                facts = decompose_change(df, dcol, metric, tuple(map(str, base)), tuple(map(str, cur)), dims, per_day)
            except ValueError as e:
                st.error(str(e))
                facts = None
            if facts and not facts.get("note"):
                k1, k2, k3 = st.columns(3)
                k1.metric("База", f"{facts['base_value']:,}")
                k2.metric("Аномалія", f"{facts['current_value']:,}", f"{facts['change_pct']}%")
                k3.metric("Найкраще пояснює розріз", facts["best_explaining_dimension"])
                best = next(d for d in facts["dimensions"] if d["dimension"] == facts["best_explaining_dimension"])
                seg = pd.DataFrame(best["segments"])
                st.plotly_chart(px.bar(seg, x="segment", y=["contribution_pct", "base_share_pct"], barmode="group",
                                       title=f"Внесок сегментів у зміну vs їхня частка в базі ({best['dimension']})",
                                       labels={"value": "%", "variable": ""}), width="stretch")
                with st.expander("Розклад по всіх розрізах"):
                    for d in facts["dimensions"]:
                        st.markdown(f"**{d['dimension']}** — пояснювальна сила {d['explanatory_power_pct']}%")
                        st.dataframe(pd.DataFrame(d["segments"]), hide_index=True, width="stretch")

                if st.button("🔍 Пояснити причину", type="primary"):
                    llm = get_llm()
                    if llm:
                        try:
                            with st.spinner("Gemini шукає причину…"):
                                st.session_state["anom"] = explain_anomaly(
                                    df, llm, dcol, metric, tuple(map(str, base)), tuple(map(str, cur)), dims,
                                    dataset_name, per_day)
                                st.session_state["anom"]["model"] = llm.used_model
                        except (LLMError, ValueError) as e:
                            st.error(str(e))
                res = st.session_state.get("anom")
                if res and res["report"] and res["facts"] == facts:
                    rep = res["report"]
                    st.markdown(f"**Підсумок.** {rep.summary}")
                    st.dataframe(pd.DataFrame([d.model_dump() for d in rep.main_drivers]), hide_index=True,
                                 width="stretch")
                    a, b = st.columns(2)
                    a.markdown("**Гіпотези причини**\n" + "\n".join(f"- {x}" for x in rep.hypotheses))
                    b.markdown("**Що перевірити далі**\n" + "\n".join(f"- {x}" for x in rep.next_checks))
                    verification_badge(res["verification"], res.get("model"))
                    debug_expanders(res["prompt"], rep)
                    # у summary передаємо і цифри, і вже відфільтровані драйвери/гіпотези з аналізу
                    st.session_state["summary_source"] = {**facts, "analysis": rep.model_dump()}
                    st.caption("Ці цифри можна передати у вкладку «Executive summary».")
            elif facts:
                st.info(facts["note"])

# ================================================================= 5. Summary
with tabs[4]:
    st.subheader("Executive summary для стейкхолдера")
    source = st.radio("Що підсумувати", ["KPI за період", "Останній аналіз аномалії"], horizontal=True)
    audience = st.selectbox("Для кого", ["CEO", "Product manager", "Маркетинг"])
    context = st.text_input("Контекст (необов'язково)", placeholder="Напр.: 29.04 запустили нову рекламну кампанію")
    metrics_payload = None
    if source == "KPI за період":
        if not date_cols:
            st.warning("Немає колонки з датою.")
        else:
            c1, c2 = st.columns(2)
            dcol5 = c1.selectbox("Колонка дати ", date_cols, key="sum_date")
            dates = pd.to_datetime(df[dcol5], errors="coerce").dropna()
            dmax = dates.max().date()
            cur = c2.date_input("Поточний період (порівняння з попереднім такої ж довжини)",
                                (dmax - timedelta(days=6), dmax), key="sum_cur")
            options = ["count: (рядки)"] + [f"{a}: {m}" for m in metrics_all if pd.api.types.is_numeric_dtype(df[m])
                                            for a in ("sum", "mean")]
            options += [f"nunique: {c}" for c in df.columns if c.endswith("user_id")]
            default = [o for o in options if o in ("sum: amount_usd", "sum: revenue_usd", "nunique: user_id",
                                                   "sum: active_users", "count: (рядки)")][:3]
            chosen = st.multiselect("Метрики", options, default=default)
            if len(cur) == 2 and chosen:
                spec = [(o.split(": ")[0], None if o.endswith("(рядки)") else o.split(": ")[1]) for o in chosen]
                try:
                    metrics_payload = kpi_pack(df, dcol5, spec, tuple(map(str, cur)))
                    st.dataframe(pd.DataFrame(metrics_payload["metrics"]), hide_index=True, width="stretch")
                    st.caption(f"Поточний: {metrics_payload['current_period']} · попередній: {metrics_payload['previous_period']}")
                except ValueError as e:
                    st.error(str(e))
    else:
        metrics_payload = st.session_state.get("summary_source")
        if not metrics_payload:
            st.info("Спершу запусти «Пояснити причину» у вкладці «Пояснення аномалій».")
        else:
            st.caption(f"Метрика: {metrics_payload['metric']}, {metrics_payload['base_period']} → {metrics_payload['current_period']}")

    if st.button("📝 Написати summary", type="primary", disabled=metrics_payload is None):
        llm = get_llm()
        if llm:
            try:
                with st.spinner("Gemini пише summary…"):
                    st.session_state["summary"] = executive_summary(metrics_payload, llm, audience, context)
                    st.session_state["summary"]["model"] = llm.used_model
            except (LLMError, ValueError) as e:
                st.error(str(e))
    res = st.session_state.get("summary")
    if res:
        rep = res["report"]
        with st.container(border=True):
            st.markdown(f"### {rep.headline}")
            st.markdown("**Що сталося**\n" + "\n".join(f"- {x}" for x in rep.what_happened))
            st.markdown(f"**Чому це важливо.** {rep.why_it_matters}")
            st.markdown("**Що робити далі**\n" + "\n".join(f"- {x}" for x in rep.next_steps))
        verification_badge(res["verification"], res.get("model"))
        text = (f"{rep.headline}\n\nЩо сталося:\n" + "\n".join(f"- {x}" for x in rep.what_happened)
                + f"\n\nЧому це важливо: {rep.why_it_matters}\n\nЩо робити далі:\n"
                + "\n".join(f"- {x}" for x in rep.next_steps))
        st.download_button("⬇️ Завантажити як .txt", text, file_name="executive_summary.txt")
        debug_expanders(res["prompt"], rep)
