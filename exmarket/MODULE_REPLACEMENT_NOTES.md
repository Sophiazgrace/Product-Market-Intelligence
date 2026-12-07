# Module replacement notes

- `notebooks/module1_final.ipynb`, `module2_final.ipynb`, and `module3_final.ipynb` were replaced with the corresponding notebooks from `product market intelligence.zip`.
- The matching output bundles were extracted into `data/module1/`, `data/module2/`, and `data/module3/`.
- The Module 1 Tweedie model is retained under its source filename and copied to the existing `module1_lightgbm.pkl` compatibility filename, plus `models/module1_lightgbm_tweedie.pkl`.
- Dashboard/application files were not modified.
- The source notebooks retain their original Kaggle input/output paths; run them in their configured Kaggle environment or update paths if running locally.
