# ExMarket — Product Market Intelligence

Offline Streamlit dashboard for an Olist 2016–2018 research project.

- The app opens on **Dataset Overview & Analysis**, with interactive visualizations from the EDA notebook and profiles for the seven cleaned Olist source tables bundled at `data/eda_source/olist_cleaned_source.zip`.
- The supplied cleaned archive does not include separate geolocation or category-translation tables; the products table already has an English category field.

- Category-week demand forecasts are comparable to naive baselines; the value is attribution.
- Momentum dominates TreeSHAP attribution; price contribution is limited in this dataset.
- Complaint themes are exploratory and quality rates should be read as tiers.
- Price analysis supports hold price, not a price intervention.
- Regional allocation improves weekly WAPE mostly through smoothing sparse state counts.

## Run

`python -m venv .venv` then `pip install -r requirements.txt`.

Run `python scripts/check_data.py`, then `streamlit run app/streamlit_app.py`.

The notebooks are view-only Kaggle artifacts; see `notebooks/README_NOTEBOOKS.md`.
