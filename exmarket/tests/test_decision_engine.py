from exmarket import loaders
from exmarket.decision_engine import compute_policy_backtest, simulate_category_counterfactual


def test_promoted_module1_and_module3_loaders() -> None:
    assert len(loaders.baselines()) == 4
    assert len(loaders.expanding_window_cv()) == 4
    assert len(loaders.shap_driver_groups()) == 4
    assert len(loaders.shap_global_importance()) == 15
    assert len(loaders.error_analysis()) == 568
    assert len(loaders.pricing_backtest()) == 2
    assert len(loaders.regional_metrics()) == 2


def test_master_table_is_category_level_with_explicit_badges() -> None:
    table = loaders.build_master_decision_table()
    assert len(table) == 71
    assert table.category_display.str.contains("_").sum() == 0
    assert set(table.is_candidate_gap.unique()) <= {"Yes", "No"}
    assert set(table.is_validated_gap.unique()) <= {"Yes", "No"}
    assert {"momentum_shap_share_pct", "price_shap_share_pct", "quality_shap_share_pct", "elasticity_95_ci_low", "elasticity_95_ci_high"} <= set(table.columns)


def test_counterfactual_obeys_causal_confidence_guardrail() -> None:
    table = loaders.build_master_decision_table()
    result = simulate_category_counterfactual("auto", 5, 20, master_table=table)
    assert result["blocked"] is True
    assert "95% interval spans zero" in " ".join(result["blocked_reasons"])
    assert result["weekly_units_95_ci_low"] <= result["weekly_units_95_ci_high"]
    assert "not a causal estimate" in result["scenario_assumption"]


def test_policy_replay_compares_four_scenarios() -> None:
    result = compute_policy_backtest(categories=["auto"])
    assert result.policy.tolist() == [
        "Static Pricing",
        "Naive Unguarded Elasticity",
        "Defect-Only Remediation",
        "Closed-Loop XAI Guardrailed Policy",
    ]
    assert result.evaluation_type.str.contains("not a causal").all()
