from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd

from . import loaders

QUALITY_SEVERITY_THRESHOLD = 0.50
QUALITY_SHAP_THRESHOLD_PCT = 10.0


def _as_row(category: str, table: pd.DataFrame) -> pd.Series:
    rows = table.loc[table["category"].eq(category)]
    if rows.empty:
        raise KeyError(f"Category not present in saved decision evidence: {category}")
    return rows.iloc[0]


def simulate_category_counterfactual(
    category: str,
    price_delta_pct: float = 0.0,
    defect_reduction_pct: float = 0.0,
    *,
    master_table: pd.DataFrame | None = None,
    attribution_data: pd.DataFrame | None = None,
    elasticity_data: pd.DataFrame | None = None,
    recommendations_data: pd.DataFrame | None = None,
    quality_severity_threshold: float = QUALITY_SEVERITY_THRESHOLD,
    quality_shap_threshold_pct: float = QUALITY_SHAP_THRESHOLD_PCT,
) -> dict:
    """Return an assumption-based weekly scenario with explicit guardrail verdicts.

    Defect reduction is translated to a sensitivity scenario using quality SHAP
    share as a scale factor. This is not a causal effect estimate.
    """
    if price_delta_pct <= -100:
        raise ValueError("Price delta must be greater than -100%.")
    if not 0 <= defect_reduction_pct <= 100:
        raise ValueError("Defect reduction must be between 0 and 100%.")
    table = master_table if master_table is not None else loaders.build_master_decision_table()
    row = _as_row(category, table)
    elas = elasticity_data if elasticity_data is not None else loaders.elasticity()
    e = _as_row(category, elas)
    recs = recommendations_data if recommendations_data is not None else loaders.recommendations()
    rec = _as_row(category, recs)
    attribution_frame = attribution_data if attribution_data is not None else loaders.attribution()
    series = attribution_frame.loc[attribution_frame.category.eq(category)].sort_values("week")
    if series.empty:
        raise KeyError(f"No saved forecast trajectory for category: {category}")
    base_units = float(series.iloc[-1]["prediction"])

    channels = loaders.channel_profile()
    channel = channels.loc[channels.category.eq(category)]
    base_price = float(channel.gmv.sum() / channel.units.sum()) if not channel.empty and channel.units.sum() else float("nan")
    beta = float(e.beta)
    se = float(e.se)
    ci_low, ci_high = beta - 1.96 * se, beta + 1.96 * se
    price_factor = (1 + price_delta_pct / 100) ** beta
    low_factor = (1 + price_delta_pct / 100) ** ci_low
    high_factor = (1 + price_delta_pct / 100) ** ci_high
    quality_share = float(row.get("quality_shap_share_pct", 0.0) or 0.0)
    severity = float(row.get("severity_component", 0.0) or 0.0)
    quality_factor = 1 + (defect_reduction_pct / 100) * quality_share / 100
    projected_units = base_units * price_factor * quality_factor
    units_low = base_units * min(low_factor, high_factor) * quality_factor
    units_high = base_units * max(low_factor, high_factor) * quality_factor
    new_price = base_price * (1 + price_delta_pct / 100) if np.isfinite(base_price) else float("nan")
    projected_revenue = projected_units * new_price if np.isfinite(new_price) else float("nan")
    revenue_low = units_low * new_price if np.isfinite(new_price) else float("nan")
    revenue_high = units_high * new_price if np.isfinite(new_price) else float("nan")

    reasons = []
    if price_delta_pct > 0 and ci_low <= 0 <= ci_high:
        reasons.append("Price elasticity 95% interval spans zero.")
    if price_delta_pct > 0 and severity >= quality_severity_threshold and quality_share >= quality_shap_threshold_pct:
        reasons.append("Quality severity and Quality SHAP share exceed the price-hike guardrail thresholds.")
    blocked = bool(reasons)
    verdict = "BLOCKED — hold price" if blocked else ("WITHIN GUARDRAILS" if price_delta_pct else "BASELINE PRICE")
    return {
        "category": category,
        "category_display": str(row.get("category_display", category.replace("_", " ").title())),
        "requested_price_delta_pct": float(price_delta_pct),
        "defect_reduction_pct": float(defect_reduction_pct),
        "base_weekly_units": base_units,
        "projected_weekly_units": projected_units,
        "weekly_units_95_ci_low": units_low,
        "weekly_units_95_ci_high": units_high,
        "base_average_price": base_price,
        "scenario_price": new_price,
        "projected_weekly_revenue": projected_revenue,
        "weekly_revenue_95_ci_low": revenue_low,
        "weekly_revenue_95_ci_high": revenue_high,
        "elasticity": beta,
        "elasticity_95_ci_low": ci_low,
        "elasticity_95_ci_high": ci_high,
        "quality_shap_share_pct": quality_share,
        "quality_severity_component": severity,
        "guardrail_verdict": verdict,
        "blocked": blocked,
        "blocked_reasons": reasons,
        "action": str(rec.action),
        "scenario_assumption": "Defect reduction sensitivity equals defect reduction fraction × Quality SHAP share. This is illustrative and not a causal estimate.",
    }


def compute_policy_backtest(
    categories: list[str] | None = None,
    price_delta_pct: float = 5.0,
    defect_reduction_pct: float = 20.0,
    *,
    master_table: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Compare four policy scenarios over saved category evidence.

    This is a counterfactual policy replay, not a historical treatment-effect
    backtest. The separately reported observed price-direction test remains the
    empirical evidence for policy performance.
    """
    table = master_table if master_table is not None else loaders.build_master_decision_table()
    selected = set(categories) if categories is not None else set(table.category)
    table = table.loc[table.category.isin(selected) & table.beta.notna()]
    observed = loaders.pricing_backtest()
    observed_test = observed.loc[observed["n"].fillna(0).gt(0)].iloc[0] if observed["n"].fillna(0).gt(0).any() else None
    policies = [
        ("Static Pricing", 0.0, 0.0, "Hold the current price and defect rate."),
        ("Naive Unguarded Elasticity", price_delta_pct, 0.0, "Apply the requested price move from the point elasticity, without uncertainty guardrails."),
        ("Defect-Only Remediation", 0.0, defect_reduction_pct, "Hold price and apply an illustrative defect-reduction sensitivity."),
        ("Closed-Loop XAI Guardrailed Policy", price_delta_pct, defect_reduction_pct, "Apply the requested scenario only where both price and quality guardrails permit it."),
    ]
    outputs = []
    for name, price_move, defect_move, description in policies:
        results = []
        guardrail_flags = 0
        for category in table.category:
            result = simulate_category_counterfactual(category, price_move, defect_move, master_table=table)
            guardrail_flags += int(result["blocked"])
            if name == "Closed-Loop XAI Guardrailed Policy" and result["blocked"]:
                result = simulate_category_counterfactual(category, 0.0, defect_move, master_table=table)
            results.append(result)
        frame = pd.DataFrame(results)
        outputs.append({
            "policy": name,
            "categories": len(frame),
            "guardrail_flags_triggered": guardrail_flags,
            "price_moves_blocked": guardrail_flags if name == "Closed-Loop XAI Guardrailed Policy" else 0,
            "mean_projected_weekly_units": frame.projected_weekly_units.mean(),
            "portfolio_projected_weekly_revenue": frame.projected_weekly_revenue.sum(min_count=1),
            "policy_description": description,
            "evaluation_type": "Counterfactual scenario replay; not a causal or historical policy-effect estimate",
            "observed_directional_test_hit_rate": float(observed_test.hit_rate) if observed_test is not None else np.nan,
            "observed_directional_test_n": int(observed_test["n"]) if observed_test is not None else 0,
            "observed_directional_test_p_value": float(observed_test.p_value) if observed_test is not None else np.nan,
        })
    return pd.DataFrame(outputs)



