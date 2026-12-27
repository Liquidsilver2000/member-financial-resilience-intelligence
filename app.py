"""Interactive synthetic cash-flow state discovery and stress testing."""

from __future__ import annotations

import plotly.express as px
import streamlit as st

from src.model import (
    FEATURES,
    calculate_transition_matrix,
    fit_resilience_model,
    generate_member_panel,
    simulate_stress_scenario,
)

st.set_page_config(
    page_title="Member Financial Resilience Intelligence",
    page_icon="R",
    layout="wide",
)
st.markdown(
    """
    <style>
    [data-testid="stAppViewContainer"] { background: #07111f; color: #eef5ff; }
    [data-testid="stSidebar"] { background: #0d1b2a; }
    .lab-banner { border: 1px solid #20cddd; border-radius: 16px; padding: 1.1rem 1.4rem;
        background: linear-gradient(115deg, #102235, #0b1524); margin-bottom: 1.2rem; }
    .lab-kicker { color: #20cddd; letter-spacing: .16em; font-size: .72rem; font-weight: 700; }
    div[data-testid="stMetric"] { background: #102235; border: 1px solid #1a5663;
        border-radius: 12px; padding: .8rem; }
    </style>
    """,
    unsafe_allow_html=True,
)
st.markdown(
    """
    <div class="lab-banner">
      <div class="lab-kicker">THE PREDICTIVE INTELLIGENCE LAB / PROJECT 06</div>
      <h1>Member Financial Resilience Intelligence</h1>
      <p>Explore synthetic liquidity states, month-to-month transitions,
         and transparent stress scenarios.</p>
    </div>
    """,
    unsafe_allow_html=True,
)
st.warning(
    "Synthetic cash-flow analysis only. These clusters are not credit scores, financial advice, "
    "eligibility rules, or diagnoses of real people."
)

with st.sidebar:
    st.header("Scenario controls")
    member_count = st.slider("Synthetic members", 100, 500, 240, step=20)
    month_count = st.slider("History length (months)", 12, 30, 18, step=3)
    seed = st.number_input("Random seed", min_value=0, max_value=99_999, value=42)
    income_shock = st.slider("Monthly income reduction (%)", 0, 35, 10, step=1)
    expense_shock = st.slider("Essential and discretionary cost increase (%)", 0, 25, 5, step=1)

panel = generate_member_panel(
    n_members=member_count, n_months=month_count, random_state=int(seed)
)
labeled, scaler, model, state_names = fit_resilience_model(panel, random_state=int(seed))
stress = simulate_stress_scenario(
    labeled,
    scaler,
    model,
    state_names,
    income_reduction_pct=float(income_shock),
    expense_increase_pct=float(expense_shock),
)
transitions = calculate_transition_matrix(labeled)
standardized_panel = scaler.transform(labeled[FEATURES])
model_aic = model.aic(standardized_panel)
model_bic = model.bic(standardized_panel)
strained_share = stress["state_after_stress"].eq("Liquidity stress").mean()
state_rank = {state: index for index, state in enumerate(
    ["Liquidity stress", "Watch", "Resilient"]
)}
shifted_worse = (
    stress["state_after_stress"].map(state_rank)
    < stress["state_before_stress"].map(state_rank)
).mean()

kpis = st.columns(4)
kpis[0].metric("Members in stress state", f"{strained_share:.1%}")
kpis[1].metric("Shift to a lower state", f"{shifted_worse:.1%}")
kpis[2].metric("Mean stressed buffer", f"{stress['buffer_after_stress'].mean():.1f} mo")
kpis[3].metric("Member-month observations", f"{len(labeled):,}")

state_tab, explore_tab, workflow_tab = st.tabs(
    ["Resilience scenario", "Data exploration", "Technical workflow"]
)
with state_tab:
    left, right = st.columns(2)
    with left:
        state_counts = stress["state_after_stress"].value_counts().reindex(
            ["Liquidity stress", "Watch", "Resilient"], fill_value=0
        ).rename_axis("state").reset_index(name="members")
        fig = px.bar(
            state_counts,
            x="state",
            y="members",
            color="state",
            title="Latest member states after selected stress",
            color_discrete_map={
                "Liquidity stress": "#ff8b72",
                "Watch": "#f5a742",
                "Resilient": "#20cddd",
            },
        )
        fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, width="stretch")
    with right:
        fig = px.imshow(
            transitions,
            text_auto=".0%",
            aspect="auto",
            color_continuous_scale=["#102235", "#20cddd"],
            title="Observed month-to-month state transition rates",
            labels={"x": "Next month", "y": "Current month", "color": "Probability"},
        )
        fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, width="stretch")
    st.subheader("Member-level stress comparison")
    st.dataframe(
        stress[
            [
                "member_id",
                "state_before_stress",
                "state_after_stress",
                "surplus_before_stress",
                "surplus_after_stress",
                "buffer_before_stress",
                "buffer_after_stress",
            ]
        ].sort_values("buffer_after_stress").head(100),
        width="stretch",
        hide_index=True,
    )

with explore_tab:
    monthly_summary = labeled.groupby(["month", "state"], as_index=False).agg(
        mean_liquid_buffer=("liquid_buffer_months", "mean"),
        mean_surplus=("monthly_surplus", "mean"),
        member_months=("member_id", "size"),
    )
    fig = px.line(
        monthly_summary,
        x="month",
        y="mean_liquid_buffer",
        color="state",
        markers=True,
        title="Average synthetic liquid-buffer months by inferred state",
        color_discrete_map={
            "Liquidity stress": "#ff8b72",
            "Watch": "#f5a742",
            "Resilient": "#20cddd",
        },
    )
    fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig, width="stretch")
    st.dataframe(labeled.head(60), width="stretch", hide_index=True)

with workflow_tab:
    st.subheader("Liquidity-state modeling workflow")
    st.markdown(
        """
        1. Simulate monthly income, expenses, obligations, and balances.
        2. Engineer surplus, liquid buffer, essential-cost ratio, and recent income volatility.
        3. Standardize those features and fit a three-component Gaussian mixture.
        4. Order components by observed buffer and surplus; estimate member-level state transitions.
        5. Apply the selected income/cost shocks to the latest member snapshot and reclassify it.
        """
    )
    st.info(
        "Unsupervised states are descriptive and depend on the generated cohort and seed. "
        "The stress scenario is a one-month arithmetic shock, not a forecast or causal estimate."
    )
    diagnostic_columns = st.columns(2)
    diagnostic_columns[0].metric("In-sample AIC", f"{model_aic:,.0f}")
    diagnostic_columns[1].metric("In-sample BIC", f"{model_bic:,.0f}")

left, right = st.columns(2)
left.download_button(
    "Download synthetic member-month panel",
    data=labeled.to_csv(index=False).encode("utf-8"),
    file_name="synthetic_financial_resilience_panel.csv",
    mime="text/csv",
)
right.download_button(
    "Download stress scenario",
    data=stress.to_csv(index=False).encode("utf-8"),
    file_name="synthetic_member_stress_scenario.csv",
    mime="text/csv",
)
st.caption(
    "All members, income, expenses, balances, transitions, and scenario shocks are synthetic."
)
