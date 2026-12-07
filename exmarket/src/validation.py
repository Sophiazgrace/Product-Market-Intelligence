from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from . import loaders

@dataclass
class Check:
    name: str
    ok: bool
    message: str

def run_checks() -> list[Check]:
    checks = []
    store = loaders.attribution()
    checks.append(Check("Module 1 store", len(store) == 568 and store.category.nunique() == 71 and store.week.nunique() == 8, "Expected 568 rows, 71 categories, 8 weeks"))
    wape = np.abs(store.actual - store.prediction).sum() / store.actual.sum() * 100
    checks.append(Check("Module 1 WAPE", abs(wape - 31.63) <= .05, f"Computed {wape:.2f}%"))
    q = loaders.quality()
    checks.append(Check("Module 2 quality", q.need_label.str.startswith("Product quality").all(), f"{len(q)} quality categories"))
    rec = loaders.recommendations()
    checks.append(Check("Module 3 holds", len(rec) == 42 and rec.action.str.startswith("Hold").all(), f"{len(rec)} recommendation rows"))
    el = loaders.elasticity().set_index("category")
    rr = rec.set_index("category")
    shared = el.index.intersection(rr.index)
    cols = [c for c in ["beta", "ci_low", "ci_high", "elasticity_status"] if c in el and c in rr]
    consistent = all(np.allclose(el.loc[shared, c], rr.loc[shared, c], equal_nan=True) if c != "elasticity_status" else el.loc[shared, c].eq(rr.loc[shared, c]).all() for c in cols)
    checks.append(Check("Module 3 consistency", consistent, "Elasticity and recommendation fields agree"))
    for name, loader in (("Module 1 baselines", loaders.baselines), ("Module 1 expanding CV", loaders.expanding_window_cv), ("Module 1 SHAP driver groups", loaders.shap_driver_groups), ("Module 1 SHAP importance", loaders.shap_global_importance), ("Module 1 error analysis", loaders.error_analysis), ("Module 3 pricing backtest", loaders.pricing_backtest), ("Module 3 regional backtest", loaders.regional_metrics)):
        try:
            frame = loader()
            ok = len(frame) > 0 and len(frame.columns) > 0
            message = f"{len(frame)} saved rows"
        except Exception as exc:
            ok, message = False, str(exc)
        checks.append(Check(name, ok, message))
    try:
        table = loaders.build_master_decision_table()
        checks.append(Check("Unified category table", table.category.nunique() == 71 and len(table) == 71, f"{len(table)} categories"))
    except Exception as exc:
        checks.append(Check("Unified category table", False, str(exc)))
    return checks
