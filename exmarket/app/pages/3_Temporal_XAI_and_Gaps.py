from pathlib import Path
import sys
import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from exmarket import loaders
from exmarket.brazil_map import brazil_scattergeo, portfolio_hotspots

st.title("Temporal XAI and unmet needs")
st.write("Track how model attribution changes over time, inspect uncertainty in category price estimates, and review the SHAP-gated review themes.")

time = loaders.temporal_driver_groups()
if not time.empty:
    st.plotly_chart(px.area(time, x="week", y="shap_share_pct", color="driver_group", groupnorm="percent", title="Weekly TreeSHAP driver-group shares", labels={"week": "Forecast week", "shap_share_pct": "Share of absolute SHAP (%)", "driver_group": "Driver group"}), use_container_width=True)
st.caption("Weekly shares use absolute saved SHAP contributions normalized across groups. SHAP is explanatory for this model and does not establish causal impact.")

elasticity = loaders.elasticity().copy().sort_values("beta")
elasticity["elasticity_90_low"] = elasticity.ci_low
elasticity["elasticity_90_high"] = elasticity.ci_high
elasticity["Category"] = elasticity.category.str.replace("_", " ").str.title()
height = max(600, 30 * len(elasticity) + 160)
fig = px.scatter(elasticity, x="beta", y="Category", error_x=elasticity.elasticity_90_high - elasticity.beta, error_x_minus=elasticity.beta - elasticity.elasticity_90_low, color="elasticity_status", hover_data={"n_weeks": True, "n_units": True}, labels={"beta": "Price elasticity", "elasticity_status": "Evidence status"}, title="Category price elasticity · saved Module 3 90% confidence intervals", height=height)
fig.add_vline(x=0, line_dash="dash", line_color="gray")
fig.update_layout(yaxis={"categoryorder": "array", "categoryarray": elasticity.Category.tolist()})
st.plotly_chart(fig, use_container_width=True)
st.caption("Intervals use the saved Module 3 90% confidence bounds; they are observational, not causal estimates.")

st.subheader("SHAP-gated BERT unmet-need evidence")
gaps = loaders.market_gaps().copy()
if "shap_evidence_available" in gaps:
    gaps = gaps.loc[gaps.shap_evidence_available.astype(str).str.lower().isin(["true", "1", "yes"])]
gaps["Category"] = gaps.category.str.replace("_", " ").str.title()
cols = [col for col in ["Category", "need_label", "cluster_theme", "need_review_count", "need_per_1000_units", "unmet_need_score", "review_sentiment_shap_sum", "is_candidate_gap", "validation_status"] if col in gaps]
if "unmet_need_score" in gaps:
    gaps = gaps.sort_values("unmet_need_score", ascending=False)
st.dataframe(gaps[cols].rename(columns={"need_label": "Need theme", "cluster_theme": "Dominant theme", "need_review_count": "Matched reviews", "need_per_1000_units": "Complaints / 1k units", "unmet_need_score": "Unmet-need score", "review_sentiment_shap_sum": "Review SHAP sum", "is_candidate_gap": "Candidate signal", "validation_status": "Audit status"}), use_container_width=True, hide_index=True)
st.caption("Themes come from review text, with rating-derived BERT sentiment and demand-model SHAP evidence. They identify signals for further research, not confirmed market gaps.")


st.subheader("Brazil portfolio hotspot map")
portfolio = portfolio_hotspots(loaders.hotspots())
map_col, table_col = st.columns([1.7, 1])
with map_col:
    st.plotly_chart(brazil_scattergeo(portfolio, "Portfolio-wide state demand hotspots"), use_container_width=True)
with table_col:
    st.markdown("**Top states · portfolio totals**")
    top_states = portfolio.head(10)[["state", "units_recent12", "hotspot_score", "growth", "rank_in_category"]].rename(columns={"state": "UF", "units_recent12": "Units · 12 weeks", "hotspot_score": "Hotspot score", "growth": "Growth", "rank_in_category": "Rank"})
    st.dataframe(top_states.style.format({"Units · 12 weeks": "{:,.0f}", "Hotspot score": "{:.2f}", "Growth": "{:+.1%}", "Rank": "{:.0f}"}, na_rep="—"), use_container_width=True, hide_index=True)
st.caption("Portfolio totals sum saved category demand by state. Hotspot scores are weighted by recent 12-week units; bubble locations are approximate UF centroids.")
