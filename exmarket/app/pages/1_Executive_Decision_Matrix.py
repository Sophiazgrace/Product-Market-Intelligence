from pathlib import Path
import sys
import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from exmarket import loaders
from exmarket.decision_engine import simulate_category_counterfactual

st.title("Executive decision matrix")
st.write("Review portfolio scale, evidence-based guardrails, and category signals together before selecting follow-up work.")
metrics = loaders.metrics()
master = loaders.build_master_decision_table()
channel = loaders.channel_profile()
portfolio_gmv = float(channel.gmv.sum()) if "gmv" in channel else float("nan")
price_ready = loaders.elasticity()
blocked = int(((price_ready.beta - 1.96 * price_ready.se <= 0) & (price_ready.beta + 1.96 * price_ready.se >= 0)).sum())
quality_gates = int(((master.severity_component.fillna(0) >= .5) & (master.quality_shap_share_pct.fillna(0) >= 10)).sum())

c1, c2, c3, c4 = st.columns(4)
c1.metric("Observed portfolio GMV", f"R$ {portfolio_gmv:,.0f}", "Historical marketplace value")
c2.metric("Categories in decision matrix", f"{len(master)}")
c3.metric("Price moves requiring hold", f"{blocked} / {len(price_ready)}", "95% elasticity interval spans zero")
c4.metric("Quality guardrail flags", f"{quality_gates}", "Severity and Quality SHAP thresholds")

st.subheader("Strategic decision quadrant")
quad = master.dropna(subset=["momentum_shap_share_pct", "need_per_1000_units"]).copy()
quad["need_score"] = quad["need_per_1000_units"]
quad["category_display"] = quad["category_display"].astype(str)
fig = px.scatter(quad, x="momentum_shap_share_pct", y="need_score", color="action_clean", size="unmet_need_score", hover_name="category_display", hover_data={"momentum_shap_share_pct": ":.1f", "need_score": ":.1f", "unmet_need_score": ":.3f", "dominant_theme": True}, labels={"momentum_shap_share_pct": "Demand momentum SHAP share (%)", "need_score": "Audited complaints per 1,000 units", "action_clean": "Saved price action"}, title="Momentum contribution and review-based unmet-need signal")
fig.update_layout(height=510)
st.plotly_chart(fig, use_container_width=True)
st.caption("The axes measure model attribution and complaint density. They do not establish a causal connection or show that an intervention will improve outcomes.")

st.subheader("Unified category decision table")
columns = ["category_display", "forecast_weekly_units", "momentum_shap_share_pct", "price_shap_share_pct", "quality_shap_share_pct", "need_per_1000_units", "unmet_need_score", "dominant_theme", "is_candidate_gap", "is_validated_gap", "beta", "elasticity_95_ci_low", "elasticity_95_ci_high", "action_clean", "evidence_grade"]
visible = master[[c for c in columns if c in master]].rename(columns={"category_display": "Category", "forecast_weekly_units": "Forecast units / week", "momentum_shap_share_pct": "Momentum SHAP %", "price_shap_share_pct": "Price SHAP %", "quality_shap_share_pct": "Quality SHAP %", "need_per_1000_units": "Complaints / 1k units", "unmet_need_score": "Unmet-need score", "dominant_theme": "Dominant theme", "is_candidate_gap": "Candidate signal", "is_validated_gap": "Pipeline gate flag", "beta": "Elasticity", "elasticity_95_ci_low": "Elasticity 95% low", "elasticity_95_ci_high": "Elasticity 95% high", "action_clean": "Action", "evidence_grade": "Evidence grade"})
st.dataframe(visible.style.format({"Forecast units / week": "{:,.1f}", "Momentum SHAP %": "{:.1f}", "Price SHAP %": "{:.1f}", "Quality SHAP %": "{:.1f}", "Complaints / 1k units": "{:.1f}", "Unmet-need score": "{:.3f}", "Elasticity": "{:.3f}", "Elasticity 95% low": "{:.3f}", "Elasticity 95% high": "{:.3f}"}, na_rep="—"), use_container_width=True, hide_index=True)
st.caption("The Yes/No badges reproduce saved Module 2 flags. They are pipeline fields, not a manual validation claim.")


