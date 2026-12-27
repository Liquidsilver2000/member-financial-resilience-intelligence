"""Synthetic liquidity-state discovery and member cash-flow stress scenarios."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

FEATURES = [
    "monthly_surplus",
    "liquid_buffer_months",
    "essential_cost_ratio",
    "income_volatility_3m",
]
STATE_ORDER = ["Liquidity stress", "Watch", "Resilient"]


def generate_member_panel(
    n_members: int = 240, n_months: int = 18, random_state: int = 42
) -> pd.DataFrame:
    """Create fictional monthly income, spending, and liquidity histories."""
    if n_members < 50 or n_months < 12:
        raise ValueError("Use at least 50 members and 12 months of synthetic history.")

    rng = np.random.default_rng(random_state)
    rows: list[dict[str, float | int | str]] = []
    for member_index in range(n_members):
        member_id = f"SYN-{member_index + 1:05d}"
        base_income = float(np.clip(rng.normal(4_100, 1_050), 1_500, 8_500))
        essential_ratio = float(rng.uniform(0.48, 0.78))
        obligation_ratio = float(rng.uniform(0.04, 0.22))
        balance = float(rng.gamma(2.2, 1_050))
        income_history: list[float] = []
        for month in range(n_months):
            income = max(900.0, base_income * (1 + rng.normal(0, 0.07)))
            income_history.append(income)
            event = rng.random() < 0.035
            essential = income * essential_ratio * (1.35 if event else 1.0)
            discretionary = income * rng.uniform(0.10, 0.24)
            debt_payment = income * obligation_ratio
            surplus = income - essential - discretionary - debt_payment
            balance = max(0.0, balance + surplus)
            total_outflow = essential + discretionary + debt_payment
            recent_income = income_history[-3:]
            volatility = float(np.std(recent_income) / max(np.mean(recent_income), 1.0))
            rows.append(
                {
                    "member_id": member_id,
                    "month": month + 1,
                    "monthly_income": round(income, 2),
                    "essential_expense": round(essential, 2),
                    "discretionary_spend": round(discretionary, 2),
                    "debt_payment": round(debt_payment, 2),
                    "monthly_surplus": round(surplus, 2),
                    "liquid_balance": round(balance, 2),
                    "liquid_buffer_months": round(
                        min(balance / max(total_outflow, 1.0), 36.0), 3
                    ),
                    "essential_cost_ratio": round(essential / max(income, 1.0), 4),
                    "income_volatility_3m": round(volatility, 4),
                }
            )
    return pd.DataFrame(rows)


def fit_resilience_model(
    panel: pd.DataFrame, random_state: int = 42
) -> tuple[pd.DataFrame, StandardScaler, GaussianMixture, dict[int, str]]:
    """Fit a three-state Gaussian mixture and order states by observed liquidity."""
    scaler = StandardScaler()
    scaled = scaler.fit_transform(panel[FEATURES])
    model = GaussianMixture(
        n_components=3,
        covariance_type="full",
        n_init=4,
        max_iter=250,
        reg_covar=1e-4,
        random_state=random_state,
    )
    labels = model.fit_predict(scaled)
    labeled = panel.copy()
    labeled["state_id"] = labels

    state_score = labeled.groupby("state_id").agg(
        buffer=("liquid_buffer_months", "mean"),
        surplus=("monthly_surplus", "mean"),
    )
    state_score["resilience_score"] = state_score["buffer"] + state_score["surplus"] / 4_000
    ordered_ids = state_score["resilience_score"].sort_values().index.tolist()
    state_names = {int(state_id): STATE_ORDER[rank] for rank, state_id in enumerate(ordered_ids)}
    labeled["state"] = labeled["state_id"].map(state_names)
    return labeled, scaler, model, state_names


def calculate_transition_matrix(panel: pd.DataFrame) -> pd.DataFrame:
    """Return row-normalized month-to-month transitions between inferred states."""
    ordered = panel.sort_values(["member_id", "month"]).copy()
    ordered["next_state"] = ordered.groupby("member_id")["state"].shift(-1)
    transitions = pd.crosstab(ordered["state"], ordered["next_state"], normalize="index")
    return transitions.reindex(index=STATE_ORDER, columns=STATE_ORDER, fill_value=0.0).fillna(0.0)


def simulate_stress_scenario(
    panel: pd.DataFrame,
    scaler: StandardScaler,
    model: GaussianMixture,
    state_names: dict[int, str],
    income_reduction_pct: float = 10.0,
    expense_increase_pct: float = 5.0,
) -> pd.DataFrame:
    """Reclassify each member's latest snapshot under transparent cash-flow shocks."""
    if not 0 <= income_reduction_pct <= 50 or not 0 <= expense_increase_pct <= 50:
        raise ValueError("Stress percentages must be between 0 and 50.")
    latest = (
        panel.sort_values("month")
        .groupby("member_id", as_index=False)
        .tail(1)
        .copy()
        .reset_index(drop=True)
    )
    income_factor = 1 - income_reduction_pct / 100
    expense_factor = 1 + expense_increase_pct / 100
    stressed = latest.copy()
    stressed["monthly_income"] = latest["monthly_income"] * income_factor
    stressed["essential_expense"] = latest["essential_expense"] * expense_factor
    stressed["discretionary_spend"] = latest["discretionary_spend"] * expense_factor
    stressed["monthly_surplus"] = (
        stressed["monthly_income"]
        - stressed["essential_expense"]
        - stressed["discretionary_spend"]
        - stressed["debt_payment"]
    )
    balance_after_shock = np.maximum(
        latest["liquid_balance"]
        + stressed["monthly_surplus"]
        - latest["monthly_surplus"],
        0,
    )
    stressed["liquid_buffer_months"] = balance_after_shock / (
        stressed["essential_expense"]
        + stressed["discretionary_spend"]
        + stressed["debt_payment"]
    ).clip(lower=1)
    stressed["essential_cost_ratio"] = (
        stressed["essential_expense"] / stressed["monthly_income"].clip(lower=1)
    )

    predicted_ids = model.predict(scaler.transform(stressed[FEATURES]))
    stressed["state_after_stress"] = pd.Series(predicted_ids).map(state_names)
    stressed["state_before_stress"] = latest["state"].to_numpy()
    stressed["buffer_before_stress"] = latest["liquid_buffer_months"].to_numpy()
    stressed["buffer_after_stress"] = stressed["liquid_buffer_months"]
    stressed["surplus_before_stress"] = latest["monthly_surplus"].to_numpy()
    stressed["surplus_after_stress"] = stressed["monthly_surplus"]
    return stressed
