from pathlib import Path
import sys
import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from exmarket import loaders
from exmarket.decision_engine import simulate_category_counterfactual
from exmarket.brazil_map import brazil_scattergeo, normalize_category_keys, portfolio_hotspots

st.title("Category simulator")
st.write("Explore one category at a time. The forecast response to defects is an explicitly illustrative sensitivity, not an estimated causal lift.")
master = loaders.build_master_decision_table()
simulatable = master.loc[master.beta.notna()]
category_by_display = dict(zip(simulatable.category_display, simulatable.category))
display_name = st.selectbox("Category", list(category_by_display))
category = category_by_display[display_name]
left, right = st.columns(2)
with left:
    price_delta = st.slider("Price change (%)", -15, 15, 0, 1)
with right:
    defect_reduction = st.slider("Defect reduction scenario (%)", 0, 80, 20, 5)
result = simulate_category_counterfactual(category, price_delta, defect_reduction, master_table=master)
if result["blocked"]:
    st.error("GUARDRAIL VERDICT · " + result["guardrail_verdict"] + "\n\n" + " ".join(result["blocked_reasons"]))
else:
    st.success("GUARDRAIL VERDICT · " + result["guardrail_verdict"])
st.caption(result["scenario_assumption"])

k1, k2, k3 = st.columns(3)
k1.metric("Scenario weekly units", f"{result['projected_weekly_units']:,.1f}", f"Base {result['base_weekly_units']:,.1f}")
k2.metric("Scenario weekly revenue", f"R$ {result['projected_weekly_revenue']:,.0f}" if pd.notna(result["projected_weekly_revenue"]) else "Unavailable")
saved_elasticity = loaders.elasticity().loc[lambda d: d.category.eq(category)].iloc[0]
k3.metric("Elasticity 90% CI", f"[{saved_elasticity.ci_low:.2f}, {saved_elasticity.ci_high:.2f}]")
st.caption(f"Scenario 95% intervals · units {result['weekly_units_95_ci_low']:,.1f}–{result['weekly_units_95_ci_high']:,.1f}; revenue R$ {result['weekly_revenue_95_ci_low']:,.0f}–R$ {result['weekly_revenue_95_ci_high']:,.0f}. Revenue uses historical GMV per unit as an average-price proxy.")

st.subheader("TreeSHAP driver decomposition")
row = master.loc[master.category.eq(category)].iloc[0]
shap_columns = {"Demand momentum": "momentum_shap_share_pct", "Price": "price_shap_share_pct", "Quality / review signals": "quality_shap_share_pct", "Category identity": "category_shap_share_pct"}
driver = pd.DataFrame([{"Driver": name, "Share (%)": float(row.get(col, 0) or 0)} for name, col in shap_columns.items()])
st.plotly_chart(px.bar(driver.sort_values("Share (%)"), x="Share (%)", y="Driver", orientation="h", title=f"Saved attribution shares · {display_name}"), use_container_width=True)
st.caption("Absolute SHAP contributions are aggregated over the saved attribution window and normalized within category; they describe model attribution, not intervention effects.")

st.subheader("Weekly actual and forecast trajectory")
trajectory = loaders.attribution().loc[lambda d: d.category.eq(category)].sort_values("week").copy()
trajectory["Forecast target week"] = trajectory.week + pd.Timedelta(days=7)
st.plotly_chart(px.line(trajectory, x="Forecast target week", y=["actual", "prediction"], markers=True, title=display_name), use_container_width=True)

st.subheader("Brazil execution priority")
hotspot_data = loaders.hotspots().copy()
hotspot_data["category_key"] = normalize_category_keys(hotspot_data["category"])
selected_key = normalize_category_keys(pd.Series([display_name])).iloc[0]
saved_hotspot_keys = sorted(hotspot_data["category_key"].dropna().unique())
hotspot_labels = {key.replace("_", " ").title(): key for key in saved_hotspot_keys}
state_scope_options = ["Portfolio-wide", *hotspot_labels.keys()]
default_scope = selected_key.replace("_", " ").title()
if default_scope not in state_scope_options:
    default_scope = "Portfolio-wide"
state_scope = st.selectbox("State hotspot scope", state_scope_options, index=state_scope_options.index(default_scope))
if state_scope == "Portfolio-wide":
    hotspots = portfolio_hotspots(hotspot_data)
    st.info("Portfolio-wide totals combine the saved state records across categories.")
else:
    map_category_key = hotspot_labels[state_scope]
    hotspots = hotspot_data.loc[hotspot_data["category_key"].eq(map_category_key)].drop(columns="category_key")
hotspots = hotspots.sort_values("hotspot_score", ascending=False, na_position="last")
priority_count = st.slider("States shown", 3, 12, 8)
priority = hotspots.head(priority_count).copy()
map_col, table_col = st.columns([1.7, 1])
with map_col:
    st.plotly_chart(brazil_scattergeo(priority, f"{state_scope} · highest-priority state demand signals"), use_container_width=True)
with table_col:
    st.markdown(f"**Top states · {state_scope}**")
    display = priority[["state", "units_recent12", "hotspot_score", "growth", "rank_in_category"]].rename(columns={"state": "UF", "units_recent12": "Units · 12 weeks", "hotspot_score": "Hotspot score", "growth": "Growth", "rank_in_category": "Rank"})
    st.dataframe(display.style.format({"Units · 12 weeks": "{:,.0f}", "Hotspot score": "{:.2f}", "Growth": "{:+.1%}", "Rank": "{:.0f}"}, na_rep="—"), use_container_width=True, hide_index=True)
st.caption("Bubble size represents units over the latest 12 weeks; color represents hotspot score. Centroids are approximate state centres. Choose Portfolio-wide to inspect aggregate totals; category scopes use the saved Module 3 hotspot rows.")

