from exmarket.loaders import metrics


def test_reported_module2_metrics_follow_saved_outputs() -> None:
    result = metrics()["module2"]
    assert result["usable_text_reviews"] == 37778
    assert result["bert_negative"] == 12030
    assert result["negative_buckets"] == {
        "logistics": 4578,
        "unclassified_negative": 4271,
        "product_keyword_matched": 3181,
    }
    assert result["bertopic_topics"] == 46
    assert result["bertopic_outlier_share"] == 0.471
    assert result["bert_test_accuracy"] == 0.867
    assert result["bert_macro_f1"] == 0.664
    assert result["bert_auc"] == 0.956
    assert result["tfidf_logreg"] == {"accuracy": 0.806, "macro_f1": 0.663, "auc": 0.94}
    assert result["tfidf_xgboost"]["accuracy"] == 0.850
    assert result["gate"] == {
        "mode": "strict",
        "negative_shap_threshold": -0.02,
        "rows": 9,
        "candidates": 0,
        "quality_candidates": 0,
    }


def test_reported_module3_metrics_follow_saved_outputs() -> None:
    result = metrics()["module3"]
    assert result["recommendation_rows"] == 58
    assert result["ppml_categories"] == 42
    assert result["no_reliable_sensitivity"] == 41
    assert result["inelastic"] == 1
    assert result["actions"] == {"No automatic price change": 58}
    assert result["quality_risk_assessed"] == {"not_assessed": 55, "high": 2, "lower": 1}
    assert result["bayesian"] == {"converged": True, "max_r_hat": 1.0, "min_ess_bulk": 963, "divergences": 0}
    assert result["regional_weekly_WAPE"]["model"] == 52.52
