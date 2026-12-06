"""Готує демонстраційні датасети з сирих CSV лабораторної №3 (мобільний застосунок).

Запуск:
    python prepare_data.py <папка_з_сирими_csv> [папка_виходу]

На виході (за замовчуванням у ./data):
    users.csv           — 1 рядок = 1 користувач (реєстрація + агрегати сесій, платежів, A/B-група)
    payments.csv        — 1 рядок = 1 платіж з атрибутами користувача
    daily_sessions.csv  — сесії, агреговані по дню × платформі × країні × статі
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

DATA_START = pd.Timestamp("2024-04-05")


def age_group(age: pd.Series) -> pd.Series:
    bins = [0, 17, 24, 34, 44, 54, 200]
    labels = ["<18", "18-24", "25-34", "35-44", "45-54", "55+"]
    return pd.cut(age, bins=bins, labels=labels).astype("string")


def main(raw_dir: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    reg = pd.read_csv(raw_dir / "registrations.csv", parse_dates=["reg_dt"],
                      keep_default_na=False, na_values=[""])
    countries = pd.read_csv(raw_dir / "country_info_dict.csv", keep_default_na=False)
    features = pd.read_csv(raw_dir / "feature_type_dict.csv")
    pay = pd.read_csv(raw_dir / "payments.csv", parse_dates=["pay_dt"])
    ses = pd.read_csv(raw_dir / "sessions.csv", parse_dates=["session_start_dt"],
                      usecols=["user_id", "session_start_dt", "duration"])
    split = (pd.read_csv(raw_dir / "user_split_groups.csv")
             .drop_duplicates("user_id")[["user_id", "group_id"]])

    # --- users -------------------------------------------------------------
    users = reg.merge(countries, on="country_code", how="left")
    users = users.rename(columns={"app": "platform", "country_name": "country"})
    users["reg_date"] = users["reg_dt"].dt.date
    users["is_new_user"] = users["reg_dt"] >= DATA_START
    users["age_group"] = age_group(users["age"])

    ses["session_date"] = ses["session_start_dt"].dt.date
    s_agg = ses.groupby("user_id").agg(
        sessions_cnt=("session_start_dt", "size"),
        total_minutes=("duration", lambda d: round(d.sum() / 60, 1)),
        active_days=("session_date", "nunique"),
        first_session_date=("session_date", "min"),
        last_session_date=("session_date", "max"),
    ).reset_index()

    p_agg = pay.groupby("user_id").agg(
        payments_cnt=("amount_usd", "size"),
        revenue_usd=("amount_usd", "sum"),
        first_pay_date=("pay_dt", lambda d: d.min().date()),
    ).reset_index()

    users = (users.merge(s_agg, on="user_id", how="left")
                  .merge(p_agg, on="user_id", how="left")
                  .merge(split.rename(columns={"group_id": "ab_group"}), on="user_id", how="left"))
    for col in ["sessions_cnt", "active_days", "payments_cnt"]:
        users[col] = users[col].fillna(0).astype(int)
    users["total_minutes"] = users["total_minutes"].fillna(0)
    users["revenue_usd"] = users["revenue_usd"].fillna(0).round(2)
    users["is_payer"] = users["payments_cnt"] > 0
    users["ab_group"] = users["ab_group"].map({0: "A (control)", 1: "B (test)"})

    users = users[["user_id", "reg_date", "is_new_user", "gender", "age", "age_group",
                   "platform", "country", "ab_group", "sessions_cnt", "active_days",
                   "total_minutes", "first_session_date", "last_session_date",
                   "payments_cnt", "revenue_usd", "is_payer", "first_pay_date"]]
    users.to_csv(out_dir / "users.csv", index=False)

    # --- payments ----------------------------------------------------------
    p = (pay.merge(features, on="feature_type_id", how="left")
            .merge(users[["user_id", "platform", "country", "gender", "age_group",
                          "is_new_user", "ab_group"]], on="user_id", how="left"))
    p["pay_date"] = p["pay_dt"].dt.date
    p = p.rename(columns={"feature_type_name": "feature"})
    p = p[["user_id", "pay_dt", "pay_date", "amount_usd", "feature", "platform",
           "country", "gender", "age_group", "is_new_user", "ab_group"]]
    p.to_csv(out_dir / "payments.csv", index=False)

    # --- daily sessions ------------------------------------------------------
    s = ses.merge(users[["user_id", "platform", "country", "gender"]], on="user_id", how="left")
    # Країни з малою кількістю сесій об'єднуємо в "Other", щоб таблиця була компактною
    top = s["country"].value_counts().head(25).index
    s["country"] = np.where(s["country"].isin(top), s["country"], "Other")
    daily = (s.groupby(["session_date", "platform", "country", "gender"], dropna=False)
              .agg(sessions=("user_id", "size"),
                   active_users=("user_id", "nunique"),
                   total_minutes=("duration", lambda d: round(d.sum() / 60, 1)))
              .reset_index())
    daily.to_csv(out_dir / "daily_sessions.csv", index=False)

    for name in ["users.csv", "payments.csv", "daily_sessions.csv"]:
        df = pd.read_csv(out_dir / name)
        print(f"{name}: {len(df):,} рядків × {df.shape[1]} колонок")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    main(Path(sys.argv[1]), Path(sys.argv[2]) if len(sys.argv) > 2 else Path("data"))
