from __future__ import annotations

import json
import sys
from decimal import Decimal, ROUND_HALF_EVEN
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from config import DATA_DIR


def _csv(path: Path, dates: tuple[str, ...] = ()) -> pd.DataFrame:
    frame = pd.read_csv(path)
    for col in dates:
        if col in frame:
            frame[col] = pd.to_datetime(frame[col], errors="coerce")
    if "category" in frame:
        frame["category"] = frame["category"].astype(str).str.strip()
    return frame.rename(columns={"ci95_±": "ci95_half_width", "ci95_�": "ci95_half_width"})


def _module1(name: str) -> pd.DataFrame:
    return _csv(DATA_DIR / "module1" / name)


def _module2(name: str) -> pd.DataFrame:
    return _csv(DATA_DIR / "module2" / name)


def _module3(name: str) -> pd.DataFrame:
    return _csv(DATA_DIR / "module3" / name)


def metrics() -> dict:
    """Load the report and refresh Module 2/3 summaries from saved outputs."""
    report = json.loads((DATA_DIR / "reported_metrics.json").read_text(encoding="utf-8"))

    m2_audit = _module2("module2_bert_sentiment_audit.csv")
    buckets_frame = _module2("module2_negative_buckets.csv")
    bucket_names = {"product": "product_keyword_matched"}
    buckets = {
        bucket_names.get(str(row.bucket), str(row.bucket)): int(row.reviews)
        for row in buckets_frame.itertuples()
        if str(row.bucket) != "not_negative"
    }
    topics = _module2("module2_cluster_selection.csv")
    topics["topic_id"] = pd.to_numeric(topics["topic_id"], errors="coerce")
    topics["review_count"] = pd.to_numeric(topics["review_count"], errors="coerce").fillna(0)
    outliers = topics.loc[topics.topic_id.eq(-1), "review_count"].sum()
    topic_reviews = topics["review_count"].sum()
    baselines = _module2("module2_sentiment_baselines.csv")

    def baseline_for(token: str) -> dict:
        match = baselines.loc[baselines["model"].astype(str).str.lower().str.contains(token)]
        if match.empty:
            return {}
        row = match.iloc[0]
        def rounded_metric(value: object) -> float:
            return float(Decimal(str(value)).quantize(Decimal("0.001"), rounding=ROUND_HALF_EVEN))

        return {
            "accuracy": rounded_metric(row["accuracy"]),
            "macro_f1": rounded_metric(row["macro_f1"]),
            **({"auc": rounded_metric(row["roc_auc_ovr"])} if pd.notna(row.get("roc_auc_ovr")) else {}),
        }

    gaps = _module2("module2_market_gap_audited.csv")
    def count_true(series: pd.Series) -> int:
        return int(series.astype(str).str.strip().str.lower().isin({"true", "1", "yes"}).sum())

    gate = {
        "mode": str(gaps["shap_gate_mode"].dropna().iloc[0]),
        "negative_shap_threshold": float(pd.to_numeric(gaps["negative_shap_threshold"], errors="coerce").dropna().iloc[0]),
        "rows": int(len(gaps)),
        "candidates": count_true(gaps["is_candidate_gap"]),
        "quality_candidates": count_true(gaps["is_quality_gap_candidate"]),
    }
    report["module2"] = {
        "usable_text_reviews": int(len(m2_audit)),
        "bert_negative": int(sum(buckets.values())),
        "negative_buckets": buckets,
        "bertopic_topics": int(topics.loc[topics.topic_id.ne(-1), "topic_id"].nunique()),
        "bertopic_outlier_share": round(float(outliers / topic_reviews), 3) if topic_reviews else 0.0,
        "bert_test_accuracy": baseline_for("bert").get("accuracy"),
        "bert_macro_f1": baseline_for("bert").get("macro_f1"),
        "bert_auc": baseline_for("bert").get("auc"),
        "tfidf_logreg": baseline_for("logistic"),
        "tfidf_xgboost": baseline_for("xgboost"),
        "gate": gate,
    }

    rec = recommendations()
    rec_actions = rec["action"].astype(str).map(lambda value: value.split("—", 1)[0].split("(", 1)[0].strip())
    action_counts = {str(k): int(v) for k, v in rec_actions.value_counts().items()}
    risk_counts = {str(k).replace(" ", "_").lower(): int(v) for k, v in rec["quality_risk"].value_counts(dropna=False).items()}
    elas = elasticity()
    elas_status = elas["elasticity_status"].fillna("").astype(str).str.lower()
    bayes_frame = _module3("module3_bayesian_hierarchical_summary.csv")
    bayes = bayes_frame.iloc[0]
    config = json.loads((DATA_DIR / "module3" / "module3_config.json").read_text(encoding="utf-8"))
    price_test = pricing_backtest()
    price_test = price_test.loc[pd.to_numeric(price_test["n"], errors="coerce").fillna(0).gt(0)]
    price_result = price_test.iloc[0] if not price_test.empty else None
    regional = regional_metrics()
    weekly = regional.loc[regional["grain"].eq("category-state-week")]
    weekly_result = weekly.iloc[0] if not weekly.empty else None
    report["module3"] = {
        "recommendation_rows": int(len(rec)),
        "ppml_categories": int(pd.to_numeric(elas["beta"], errors="coerce").notna().sum()),
        "no_reliable_sensitivity": int(elas_status.eq("no reliable price sensitivity").sum()),
        "inelastic": int(elas_status.str.startswith("inelastic").sum()),
        "actions": action_counts,
        "quality_risk_assessed": risk_counts,
        "bayesian": {
            "converged": bool(bayes["converged"]),
            "max_r_hat": float(bayes["max_rhat"]),
            "min_ess_bulk": int(bayes["min_ess_bulk"]),
            "divergences": int(bayes["n_divergences"]),
        },
        "pooled_elasticity": config["pooled_elasticity"],
        "random_effects_mean": config["random_effects_mean_elasticity"],
        "backtest": ({"hit_rate": float(price_result["hit_rate"]), "n": int(price_result["n"]), "p_value": float(price_result["p_value"])} if price_result is not None else {}),
        "regional_weekly_WAPE": ({"model": float(weekly_result["model_WAPE"]), "persistence": float(weekly_result["persistence_WAPE"]), "ma4": float(weekly_result["ma4_WAPE"]), "category_actual_x_share": float(weekly_result["cat_actual_x_share_WAPE"])} if weekly_result is not None else {}),
    }
    return report


def module1_config() -> dict:
    return json.loads((DATA_DIR / "module1" / "module1_config.json").read_text(encoding="utf-8"))


def attribution() -> pd.DataFrame:
    return _csv(DATA_DIR / "module1" / "module1_attribution_store.csv", ("week",))


def baselines() -> pd.DataFrame:
    return _module1("module1_baselines.csv")


def expanding_window_cv() -> pd.DataFrame:
    return _module1("module1_expanding_window_cv.csv")


def shap_driver_groups() -> pd.DataFrame:
    return _module1("module1_shap_driver_groups.csv")


def shap_global_importance() -> pd.DataFrame:
    return _module1("module1_shap_global_importance.csv")


def error_analysis() -> pd.DataFrame:
    return _module1("module1_error_analysis.csv")


def temporal_driver_groups() -> pd.DataFrame:
    """Compute week-level absolute TreeSHAP shares from saved attribution rows."""
    frame = attribution()
    groups = {
        "Momentum": ["shap_units_sold", "shap_lag_1", "shap_lag_2", "shap_lag_4", "shap_lag_8", "shap_rolling_mean_4", "shap_rolling_mean_8", "shap_rolling_std_4"],
        "Price": ["shap_price_index", "shap_price_vs_ma8"],
        "Quality / review signals": ["shap_rev_count_roll4", "shap_rev_score_roll4", "shap_rev_neg_share_roll4"],
        "Category": ["shap_category"],
    }
    available = {name: [col for col in cols if col in frame] for name, cols in groups.items()}
    for name, cols in available.items():
        frame[name] = frame[cols].abs().sum(axis=1) if cols else 0.0
    out = frame.groupby("week", as_index=False)[list(available)].sum()
    total = out[list(available)].sum(axis=1).replace(0, np.nan)
    for name in available:
        out[name] = (out[name] / total * 100).fillna(0)
    return out.melt(id_vars="week", var_name="driver_group", value_name="shap_share_pct").sort_values(["week", "driver_group"])


def quality() -> pd.DataFrame:
    return _module2("module2_product_quality_gaps.csv")


def market_gaps() -> pd.DataFrame:
    return _module2("module2_market_gap_audited.csv")


def category_needs() -> pd.DataFrame:
    return _module2("module2_category_need_audited.csv")



def sentiment_baselines() -> pd.DataFrame:
    return _module2("module2_sentiment_baselines.csv")


def negative_buckets() -> pd.DataFrame:
    return _module2("module2_negative_buckets.csv")


def cluster_selection() -> pd.DataFrame:
    return _module2("module2_cluster_selection.csv")

def redundancy() -> pd.DataFrame:
    return _module2("module2_metric_redundancy_spearman.csv")


def recommendations() -> pd.DataFrame:
    return _module3("module3_recommendations.csv")


def elasticity() -> pd.DataFrame:
    return _module3("module3_category_elasticity.csv")


def hotspots() -> pd.DataFrame:
    return _module3("module3_regional_hotspots.csv")


def regional_metrics() -> pd.DataFrame:
    return _module3("module3_regional_forecast_backtest.csv")


def pricing_backtest() -> pd.DataFrame:
    return _module3("module3_pricing_backtest.csv")


def channel_profile() -> pd.DataFrame:
    return _module3("module3_channel_profile.csv")


def build_master_decision_table() -> pd.DataFrame:
    """Join saved Module 1–3 evidence at category grain; no model reruns."""
    forecast = attribution().sort_values("week").groupby("category", as_index=False).tail(1)
    forecast = forecast[["category", "week", "actual", "prediction"]].rename(
        columns={"week": "last_observed_week", "actual": "last_week_actual_units", "prediction": "forecast_weekly_units"}
    )
    source = attribution()
    groups = {
        "momentum_shap_share_pct": ["shap_units_sold", "shap_lag_1", "shap_lag_2", "shap_lag_4", "shap_lag_8", "shap_rolling_mean_4", "shap_rolling_mean_8", "shap_rolling_std_4"],
        "price_shap_share_pct": ["shap_price_index", "shap_price_vs_ma8"],
        "quality_shap_share_pct": ["shap_rev_count_roll4", "shap_rev_score_roll4", "shap_rev_neg_share_roll4"],
        "category_shap_share_pct": ["shap_category"],
    }
    for col in {c for cols in groups.values() for c in cols}:
        if col not in source:
            source[col] = 0.0
    grouped = source.groupby("category")
    shap = pd.DataFrame(index=grouped.size().index)
    totals = pd.Series(0.0, index=shap.index)
    for name, cols in groups.items():
        values = grouped[cols].apply(lambda block: block.abs().to_numpy().sum())
        shap[name] = values
        totals = totals.add(values, fill_value=0)
    shap = (shap.div(totals.replace(0, np.nan), axis=0) * 100).fillna(0).reset_index()

    need = market_gaps().sort_values("unmet_need_score", ascending=False).drop_duplicates("category")
    need_columns = [c for c in ["category", "need_per_1000_units", "unmet_need_score", "cluster_theme", "need_label", "is_candidate_gap", "is_validated_gap", "severity_component"] if c in need]
    need = need[need_columns].rename(columns={"cluster_theme": "dominant_theme"})
    for badge in ("is_candidate_gap", "is_validated_gap"):
        if badge in need:
            need[badge] = need[badge].map(lambda value: "Yes" if str(value).strip().lower() in {"true", "1", "yes"} else "No")

    e = elasticity().copy()
    if "se" in e:
        e["elasticity_95_ci_low"] = e["beta"] - 1.96 * e["se"]
        e["elasticity_95_ci_high"] = e["beta"] + 1.96 * e["se"]
    rec = recommendations().copy()
    rec["action_clean"] = rec["action"].astype(str).str.replace(r"\s*\([^)]*\)", "", regex=True).str.strip()
    rec_columns = [c for c in ["category", "action_clean", "evidence_grade", "quality_risk", "guardrail"] if c in rec]
    table = forecast.merge(shap, on="category", how="left").merge(need, on="category", how="left")
    table = table.merge(e[[c for c in ["category", "beta", "elasticity_95_ci_low", "elasticity_95_ci_high"] if c in e]], on="category", how="left")
    for badge in ("is_candidate_gap", "is_validated_gap"):
        if badge in table:
            table[badge] = table[badge].fillna("No").astype(str)
    table = table.merge(rec[rec_columns], on="category", how="left")
    table["category_display"] = table["category"].astype(str).str.replace("_", " ").str.title()
    return table.sort_values("category_display").reset_index(drop=True)


