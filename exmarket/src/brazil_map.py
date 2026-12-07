from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go


# Approximate state-centre coordinates. These locate bubbles; values come from
# the saved Module 3 state hotspot records.
STATE_CENTROIDS = {
    "AC": (-9.97, -67.81), "AL": (-9.62, -36.82), "AP": (0.03, -51.05),
    "AM": (-3.10, -60.02), "BA": (-12.97, -38.50), "CE": (-3.73, -38.53),
    "DF": (-15.79, -47.88), "ES": (-20.32, -40.34), "GO": (-16.68, -49.25),
    "MA": (-2.53, -44.30), "MT": (-15.60, -56.10), "MS": (-20.47, -54.62),
    "MG": (-19.92, -43.94), "PA": (-1.46, -48.50), "PB": (-7.12, -34.88),
    "PR": (-25.43, -49.27), "PE": (-8.05, -34.88), "PI": (-5.09, -42.80),
    "RJ": (-22.91, -43.17), "RN": (-5.79, -35.21), "RS": (-30.03, -51.23),
    "RO": (-8.76, -63.90), "RR": (2.82, -60.67), "SC": (-27.60, -48.55),
    "SP": (-23.55, -46.63), "SE": (-10.91, -37.07), "TO": (-10.18, -48.33),
}


def normalize_category_keys(values: pd.Series) -> pd.Series:
    """Normalize UI and CSV category labels to the saved snake_case key."""
    return values.astype(str).str.strip().str.lower().str.replace(" ", "_", regex=False)


def portfolio_hotspots(frame: pd.DataFrame) -> pd.DataFrame:
    """Aggregate category hotspot records to a state-level portfolio view."""
    data = frame.copy()
    numeric = ["units_recent12", "units_prior12", "forecast_units_next_week"]
    for column in numeric:
        if column not in data:
            data[column] = 0.0
        data[column] = pd.to_numeric(data[column], errors="coerce").fillna(0.0)
    if "hotspot_score" not in data:
        data["hotspot_score"] = np.nan
    data["hotspot_score"] = pd.to_numeric(data["hotspot_score"], errors="coerce")
    if "freight_ratio" not in data:
        data["freight_ratio"] = np.nan

    rows = []
    for state, group in data.groupby("state", sort=True):
        units = group["units_recent12"]
        weight = units.where(units > 0, 0)
        score = group["hotspot_score"]
        valid = score.notna() & weight.gt(0)
        score_value = float(np.average(score[valid], weights=weight[valid])) if valid.any() else float(score.mean()) if score.notna().any() else np.nan
        freight = pd.to_numeric(group["freight_ratio"], errors="coerce")
        freight_valid = freight.notna() & weight.gt(0)
        rows.append({
            "category": "portfolio",
            "state": state,
            "units_recent12": float(units.sum()),
            "units_prior12": float(group["units_prior12"].sum()),
            "growth": (float(units.sum()) + 1) / (float(group["units_prior12"].sum()) + 1) - 1,
            "share_recent12": float(units.sum() / max(data["units_recent12"].sum(), 1)),
            "hotspot_score": score_value,
            "freight_ratio": float(np.average(freight[freight_valid], weights=weight[freight_valid])) if freight_valid.any() else np.nan,
            "forecast_units_next_week": float(group["forecast_units_next_week"].sum()),
            "rank_in_category": 0,
        })
    result = pd.DataFrame(rows)
    if not result.empty:
        result = result.sort_values("hotspot_score", ascending=False, na_position="last").reset_index(drop=True)
        result["rank_in_category"] = np.arange(1, len(result) + 1)
    return result


def brazil_scattergeo(data: pd.DataFrame, title: str = "Brazil state demand hotspots") -> go.Figure:
    """Plot state-centred bubbles, tightly cropped to Brazil."""
    points = data.copy()
    points["state"] = points["state"].astype(str).str.strip().str.upper()
    points = points.loc[points["state"].isin(STATE_CENTROIDS)].copy()
    if points.empty:
        points = pd.DataFrame(columns=["state", "units_recent12", "hotspot_score", "growth", "rank_in_category"])
    points["latitude"] = points["state"].map(lambda code: STATE_CENTROIDS[code][0])
    points["longitude"] = points["state"].map(lambda code: STATE_CENTROIDS[code][1])
    for column in ("units_recent12", "hotspot_score", "growth", "rank_in_category"):
        if column not in points:
            points[column] = np.nan
    units = pd.to_numeric(points["units_recent12"], errors="coerce").fillna(0).clip(lower=0)
    max_units = float(units.max()) if len(units) else 0.0
    size_ref = 2 * max_units / (42 ** 2) if max_units > 0 else 1
    custom = points[["units_recent12", "hotspot_score", "growth", "rank_in_category"]].to_numpy()
    figure = go.Figure(go.Scattergeo(
        lon=points["longitude"],
        lat=points["latitude"],
        text=points["state"],
        customdata=custom,
        mode="markers+text",
        textposition="top center",
        marker={
            "size": units,
            "sizemode": "area",
            "sizeref": size_ref,
            "sizemin": 6,
            "color": pd.to_numeric(points["hotspot_score"], errors="coerce"),
            "colorscale": "YlOrRd",
            "cmin": 0,
            "cmax": 1,
            "showscale": True,
            "colorbar": {"title": "Hotspot score"},
            "line": {"width": 0.7, "color": "#ffffff"},
            "opacity": 0.88,
        },
        hovertemplate=(
            "<b>%{text}</b><br>Units (latest 12 weeks): %{customdata[0]:,.0f}<br>"
            "Hotspot score: %{customdata[1]:.2f}<br>Growth vs prior 12 weeks: %{customdata[2]:+.1%}<br>"
            "Category rank: %{customdata[3]:.0f}<extra></extra>"
        ),
        name="State hotspot",
    ))
    figure.update_geos(
        scope="south america",
        projection_type="mercator",
        showland=True,
        landcolor="#eef2f6",
        showcountries=True,
        countrycolor="#64748b",
        showcoastlines=True,
        coastlinecolor="#94a3b8",
        lataxis_range=[-34, 6],
        lonaxis_range=[-75, -33],
        bgcolor="rgba(0,0,0,0)",
    )
    figure.update_layout(
        title=title,
        height=540,
        margin=dict(l=0, r=0, t=10, b=0),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return figure
