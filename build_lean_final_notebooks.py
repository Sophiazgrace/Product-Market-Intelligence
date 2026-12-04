import json
from pathlib import Path


ROOT = Path('.')

# --------------------------- Module 1 ---------------------------------
m1 = json.loads(Path(r"C:\Users\Sophia\Downloads\module-1-corrected.ipynb").read_text(encoding="utf-8"))
m1_cells = m1["cells"]
m1_cells[9]["source"] = r'''# STEP 4 — LEAN SALES TABLE FOR THE CATEGORY-WEEK PIPELINE
# The former product-week review/grid branch is intentionally removed.  It was
# unused by the final category-week model and could create misleading review
# timing diagnostics. Review signals are built later from review ANSWER times.

orders["order_purchase_timestamp"] = pd.to_datetime(
    orders["order_purchase_timestamp"], errors="coerce"
)
if "order_status" in orders.columns:
    orders = orders.loc[orders["order_status"].eq("delivered")].copy()
orders = orders.dropna(subset=["order_purchase_timestamp"])

cat_col = (
    "product_category_name_english"
    if "product_category_name_english" in products.columns
    else "product_category_name"
)
transaction_table = (
    order_items[["order_id", "product_id", "price"]]
    .merge(orders[["order_id", "order_purchase_timestamp"]], on="order_id", how="inner")
    .merge(products[["product_id", cat_col]], on="product_id", how="left")
)
transaction_table["week"] = transaction_table["order_purchase_timestamp"].dt.to_period("W").dt.start_time
transaction_table["category"] = transaction_table[cat_col].astype(str)
transaction_table = transaction_table.loc[
    ~transaction_table["category"].isin(["Unknown", "nan", "None"])
].copy()

weekly_product = (
    transaction_table.groupby(["product_id", "week", "category"], observed=True)
    .agg(
        units_sold=("product_id", "size"),
        revenue=("price", "sum"),
        avg_price=("price", "median"),
    )
    .reset_index()
)
print(f"Lean transaction table: {len(transaction_table):,} items | weekly_product: {weekly_product.shape}")
'''
# Remove the obsolete product-week preparation, modeling, and model-comparison
# cells. The retained category-week pipeline begins at the original Cell 1.
del m1_cells[10:19]
for c in m1_cells:
    c["outputs"] = []
    c["execution_count"] = None
Path("module1-lean-category-week.ipynb").write_text(json.dumps(m1, ensure_ascii=False, indent=1), encoding="utf-8")

# --------------------------- Module 3 ---------------------------------
m3 = json.loads(Path(r"C:\Users\Sophia\Downloads\module-3.py.ipynb").read_text(encoding="utf-8"))
c = m3["cells"]
c[3]["source"] = r'''# %% CELL 2 — Historical price index and category-week table
# Price is normalised against a product's strictly prior weekly median price.
# Zero-demand category weeks retain the last observed category price index, so
# PPML can genuinely include zero-demand outcomes after price history exists.
def build_cat_week(sub, baseline=None, last_w=None):
    d = sub[["product_id", "category", "week", "price"]].copy()
    pw = (d.groupby(["product_id", "category", "week"], observed=True)["price"]
            .median().rename("week_price").reset_index()
            .sort_values(["product_id", "week"]))
    g = pw.groupby("product_id", observed=True)["week_price"]
    pw["prior_price_n"] = g.cumcount()
    pw["prior_price_median"] = g.transform(
        lambda s: s.shift(1).expanding(min_periods=MIN_PRODUCT_SALES).median()
    )
    pw["log_rel"] = np.log(pw["week_price"] / pw["prior_price_median"])
    idx = (pw.loc[pw["prior_price_n"].ge(MIN_PRODUCT_SALES) & pw["log_rel"].notna()]
             .groupby(["category", "week"], observed=True)["log_rel"].mean()
             .rename("log_relprice").reset_index())
    units = d.groupby(["category", "week"], observed=True).size().rename("units").reset_index()
    end = last_w or sub["week"].max()
    parts = [pd.DataFrame({"category": cat, "week": pd.date_range(first, end, freq="W-MON")})
             for cat, first in units.groupby("category")["week"].min().items()]
    grid = (pd.concat(parts, ignore_index=True)
              .merge(units, on=["category", "week"], how="left")
              .merge(idx, on=["category", "week"], how="left")
              .sort_values(["category", "week"]).reset_index(drop=True))
    grid["units"] = grid["units"].fillna(0)
    grid["log_relprice"] = grid.groupby("category", observed=True)["log_relprice"].ffill()
    grid["lag1_log_units"] = np.log1p(grid.groupby("category", observed=True)["units"].shift(1))
    grid["ym"] = grid["week"].dt.strftime("%Y-%m")
    grid["yq"] = grid["week"].dt.to_period("Q").astype(str)
    return grid

def estimation_set(grid):
    est = grid.dropna(subset=["log_relprice", "lag1_log_units"])
    est = est.loc[~est["week"].isin(EXCLUDE_WEEKS)].copy()
    return est.loc[est.groupby("category")["units"].transform("sum").ge(30)].copy()

cat_week = build_cat_week(panel, last_w=LAST_WEEK)
est_all = estimation_set(cat_week)
print(f"cat_week: {cat_week.shape} | estimation rows: {len(est_all):,} | categories: {est_all['category'].nunique()}")
print(f"Zero-demand rows retained in estimation set: {(est_all['units'] == 0).mean():.1%}")
PRICE_LO, PRICE_HI = (float(est_all["log_relprice"].quantile(.05)),
                      float(est_all["log_relprice"].quantile(.95)))
'''

c[4]["source"] = r'''# %% CELL 3 — PPML elasticity with random-effects shrinkage and FDR audit
from statsmodels.stats.multitest import multipletests

def fit_pooled(est):
    est = est.copy(); est["cat_code"] = est["category"].astype("category").cat.codes
    m = smf.glm("units ~ log_relprice + lag1_log_units + C(category) + C(ym)", data=est,
                family=sm.families.Poisson()).fit(cov_type="cluster", cov_kwds={"groups": est["cat_code"]})
    b, se = float(m.params["log_relprice"]), float(m.bse["log_relprice"])
    return dict(beta=b, se=se, ci_low=b-Z90*se, ci_high=b+Z90*se, n_obs=len(est),
                n_cat=est["category"].nunique(), n_units=float(est["units"].sum()))

def fit_category(g):
    if len(g) < MIN_WEEKS_CAT or g["units"].sum() < MIN_UNITS_CAT or g["log_relprice"].std() < 1e-4: return None
    formula = "units ~ log_relprice + lag1_log_units + C(yq)" if g["yq"].nunique() > 1 else "units ~ log_relprice + lag1_log_units"
    try:
        m = smf.glm(formula, data=g, family=sm.families.Poisson()).fit(cov_type="HC1")
        b, se = float(m.params["log_relprice"]), float(m.bse["log_relprice"])
    except Exception: return None
    if not(np.isfinite(b) and np.isfinite(se)) or se <= 0 or se > 10 or abs(b) > 25: return None
    return dict(beta_raw=b, se_raw=se, n_weeks=len(g), n_units=float(g["units"].sum()))

def partial_pool(beta, se):
    beta, se = np.asarray(beta, float), np.asarray(se, float); w = 1/se**2
    mu_fe = (w*beta).sum()/w.sum(); q = (w*(beta-mu_fe)**2).sum(); k = len(beta)
    denom = w.sum() - (w**2).sum()/w.sum(); tau2 = max(0., (q-(k-1))/denom) if denom > 0 else 0.
    if tau2 == 0:
        mu_var = 1/w.sum()
        return np.full(k, mu_fe), np.full(k, np.sqrt(mu_var)), mu_fe, tau2, mu_var
    wr = 1/(se**2 + tau2); mu_re = (wr*beta).sum()/wr.sum(); mu_var = 1/wr.sum()
    shrink = se**2/(se**2+tau2)
    post_mean = (tau2*beta + se**2*mu_re)/(se**2+tau2)
    # Includes uncertainty in the estimated random-effects mean.
    post_var = (tau2*se**2/(tau2+se**2)) + shrink**2*mu_var
    return post_mean, np.sqrt(post_var), mu_re, tau2, mu_var

def elasticity_status(lo, hi):
    if hi < -1: return "elastic (demand falls faster than price rises)"
    if hi < 0 and lo > -1: return "inelastic (demand falls slower than price rises)"
    if hi < 0: return "negative, elastic-vs-inelastic unresolved"
    return "no reliable price sensitivity"

pooled = fit_pooled(est_all)
rows=[]
for cat, g in est_all.groupby("category", observed=True):
    r=fit_category(g)
    if r: r["category"]=cat; rows.append(r)
elas=pd.DataFrame(rows)
if len(elas) >= 5:
    elas["beta"], elas["se"], mu_re, tau2, mu_var = partial_pool(elas.beta_raw, elas.se_raw)
    RE_SUMMARY={"mean":float(mu_re),"se":float(np.sqrt(mu_var)),"ci_low":float(mu_re-Z90*np.sqrt(mu_var)),
                "ci_high":float(mu_re+Z90*np.sqrt(mu_var)),"tau2":float(tau2),"n_categories":int(len(elas))}
else:
    elas["beta"], elas["se"] = elas.beta_raw, elas.se_raw; RE_SUMMARY=None
elas["ci_low"], elas["ci_high"] = elas.beta-Z90*elas.se, elas.beta+Z90*elas.se
elas["elasticity_status"]=[elasticity_status(a,b) for a,b in zip(elas.ci_low,elas.ci_high)]
elas["p_raw"] = 2*stats.norm.sf(np.abs(elas.beta_raw/elas.se_raw))
elas["fdr_significant_90"], elas["p_fdr"], _, _ = multipletests(elas.p_raw, alpha=.10, method="fdr_bh")
print(f"Pooled elasticity: {pooled['beta']:.3f} (90% CI {pooled['ci_low']:.3f} to {pooled['ci_high']:.3f})")
if RE_SUMMARY: print(f"Random-effects mean: {mu_re:.3f} (90% CI {RE_SUMMARY['ci_low']:.3f} to {RE_SUMMARY['ci_high']:.3f})")
print(f"Category fits: {len(elas)} | FDR-significant at 90%: {int(elas.fdr_significant_90.sum())} (chance expectation: {0.10*len(elas):.1f})")
'''

# Make the forecast displayed in Cell 6 use the same smoothed allocator used
# by the regional back-test, and remove the corrupted duplicate pasted cell.
c[7]["source"] = c[7]["source"].replace(
    'hot["forecast_units_next_week"] = hot["m1_latest_forecast"] * hot["share_recent12"]',
    '''latest_origin = all_weeks[-1]
state_pos = {state: i for i, state in enumerate(states)}
hot["forecast_units_next_week"] = hot.apply(
    lambda r: r["m1_latest_forecast"] * shares_at(r["category"], latest_origin)[state_pos[r["state"]]], axis=1
)'''
)

c[11]["source"] = r'''# %% CELL 10 — Conservative decision rule (FDR + back-test + quality gates)
def revenue_effect(beta, delta): return (1+delta)**(1+beta)-1
rec = (elas[["category","beta","se","ci_low","ci_high","elasticity_status","fdr_significant_90","n_weeks","n_units"]]
       .merge(q,on="category",how="left").merge(top_regions,on="category",how="left")
       .merge(cat_chan[["category","credit_gmv_share","inst6_gmv_share","installment_heavy_high_ticket"]],on="category",how="left"))
rec["quality_risk"] = rec["quality_risk"].fillna("not assessed")
def decide(r):
    if not r["fdr_significant_90"] or not BACKTEST_PASSED:
        return pd.Series({"action":"Hold price (unvalidated elasticity; A/B test only)","price_move":0.,"rev_effect_pct":np.nan,"rev_effect_low_pct":np.nan,"rev_effect_high_pct":np.nan,"guardrail":"FDR or directional back-test did not support a price move"})
    if r["quality_risk"] == "not assessed":
        return pd.Series({"action":"Hold price (quality unassessed)","price_move":0.,"rev_effect_pct":np.nan,"rev_effect_low_pct":np.nan,"rev_effect_high_pct":np.nan,"guardrail":"Verify review coverage before any price experiment"})
    if r["quality_risk"] == "high":
        return pd.Series({"action":"Hold price (quality first)","price_move":0.,"rev_effect_pct":np.nan,"rev_effect_low_pct":np.nan,"rev_effect_high_pct":np.nan,"guardrail":"Quality complaints are above median"})
    delta = -STEP if r["elasticity_status"].startswith("elastic") else STEP
    if not (PRICE_LO <= np.log1p(delta) <= PRICE_HI):
        return pd.Series({"action":"Hold price","price_move":0.,"rev_effect_pct":np.nan,"rev_effect_low_pct":np.nan,"rev_effect_high_pct":np.nan,"guardrail":"Move would leave observed price range"})
    action = f"Test a {int(abs(delta)*100)}% " + ("price reduction" if delta < 0 else "price increase")
    lo,hi=sorted([revenue_effect(r.ci_low,delta)*100,revenue_effect(r.ci_high,delta)*100])
    return pd.Series({"action":action,"price_move":delta,"rev_effect_pct":revenue_effect(r.beta,delta)*100,"rev_effect_low_pct":lo,"rev_effect_high_pct":hi,"guardrail":""})
rec=pd.concat([rec,rec.apply(decide,axis=1)],axis=1)
rec["evidence_grade"] = np.where(rec.price_move.ne(0),"B (FDR and back-test supported)","D (hold; no validated price evidence)")
rec["channel_note"] = np.where(rec.installment_heavy_high_ticket.fillna(False),
    "Above-median 6+ installment share; test installment framing separately.","")
rec["recommendation_text"] = rec.apply(lambda r: f"{r.category}: {r.action}. {r.guardrail}".strip(),axis=1)
assumptions=["Elasticities are observational associations, not causal effects.","No cost data: revenue is not profit.","Relative prices use strictly prior product-week price history."]
'''

c[13]["source"] = r'''# %% CELL 12 — Module 3 summary
print("MODULE 3 — CONSERVATIVE SUMMARY")
print(f"Pooled elasticity: {pooled['beta']:.3f} (90% CI {pooled['ci_low']:.3f} to {pooled['ci_high']:.3f})")
if RE_SUMMARY: print(f"RE mean: {RE_SUMMARY['mean']:.3f} (90% CI {RE_SUMMARY['ci_low']:.3f} to {RE_SUMMARY['ci_high']:.3f})")
print(f"FDR-significant categories: {int(elas.fdr_significant_90.sum())} / {len(elas)}; chance expectation {0.10*len(elas):.1f}")
print(f"Quality coverage: {int((rec.quality_risk != 'not assessed').sum())} / {len(rec)}")
print(f"Price moves issued: {int(rec.price_move.ne(0).sum())}; back-test passed: {BACKTEST_PASSED}")
print(reg_metrics.to_string(index=False))
'''

for cell in c:
    cell["outputs"] = []
    cell["execution_count"] = None
Path("module3-lean-conservative.ipynb").write_text(json.dumps(m3, ensure_ascii=False, indent=1), encoding="utf-8")
print("Wrote lean Module 1 and conservative Module 3 notebooks")
