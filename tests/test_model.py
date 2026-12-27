from src.model import (
    calculate_transition_matrix,
    fit_resilience_model,
    generate_member_panel,
    simulate_stress_scenario,
)


def test_synthetic_monthly_panel_is_reproducible_and_complete():
    first = generate_member_panel(60, 12, random_state=3)
    second = generate_member_panel(60, 12, random_state=3)
    assert first.equals(second)
    assert len(first) == 60 * 12
    assert first.groupby("member_id")["month"].nunique().eq(12).all()


def test_gmm_states_and_transition_rows_are_valid():
    panel = generate_member_panel(80, 12, random_state=6)
    labeled, _, _, _ = fit_resilience_model(panel, random_state=6)
    matrix = calculate_transition_matrix(labeled)
    assert set(labeled["state"].unique()).issubset(
        {"Liquidity stress", "Watch", "Resilient"}
    )
    assert matrix.shape == (3, 3)
    assert matrix.to_numpy().min() >= 0
    assert (matrix.sum(axis=1) <= 1.000001).all()


def test_stress_scenario_does_not_improve_surplus_or_liquid_buffer():
    panel = generate_member_panel(80, 12, random_state=9)
    labeled, scaler, model, state_names = fit_resilience_model(panel, random_state=9)
    stress = simulate_stress_scenario(
        labeled, scaler, model, state_names, income_reduction_pct=15, expense_increase_pct=8
    )
    assert len(stress) == 80
    assert (stress["surplus_after_stress"] <= stress["surplus_before_stress"]).all()
    assert (stress["buffer_after_stress"] <= stress["buffer_before_stress"] + 1e-9).all()
