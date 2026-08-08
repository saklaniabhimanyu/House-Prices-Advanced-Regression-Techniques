# House Prices: Advanced Regression Techniques

My take on the classic Kaggle Ames housing competition — predicting `SalePrice` from ~80 features covering everything from lot size to kitchen quality.

The interesting part of this dataset isn't really the modeling, it's the mess: tons of missing values that actually mean something (a blank `PoolQC` means "no pool", not "unknown"), a right-skewed target that needs a log transform, and a pile of ordinal quality columns hiding in plain text. Most of the notebook is spent cleaning that up before any model sees the data.

## What's in here

- Full EDA on the Ames dataset — distributions, missingness patterns, correlation with `SalePrice`
- A shared preprocessing pipeline (imputation, encoding, scaling) so every model sees the exact same features
- A screen across 11 regressors: Lasso, Ridge, ElasticNet, plain Linear Regression, SVR, Random Forest, AdaBoost, Gradient Boosting, XGBoost, LightGBM, CatBoost
- Hyperparameter tuning on the top 3 performers (Lasso, CatBoost, ElasticNet)
- Log-RMSE as the evaluation metric throughout, matching the competition's scoring

## Why log1p on the target

`SalePrice` is heavily right-skewed — a handful of very expensive homes drag the distribution out. Training directly on raw price lets those outliers dominate the loss. Applying `log1p` to `SalePrice` (and inverting with `expm1` at prediction time) makes the target roughly normal and is also just what the competition scores you on, so there's no reason not to.

## Approach

1. **Clean and impute** — a lot of `NaN`s in this dataset aren't missing data, they're a categorical value ("None" essentially). Handled those explicitly rather than dropping or blindly imputing.
2. **Encode** — ordinal quality columns (`ExterQual`, `KitchenQual`, etc.) get mapped to their natural order instead of one-hot encoded, since "Excellent" really is better than "Good."
3. **Screen models** — ran all 11 regressors through the same pipeline with cross-validation to get a fair Log-RMSE comparison.
4. **Tune the top 3** — Lasso, CatBoost, and ElasticNet came out on top in the initial screen, so those are the ones worth spending tuning budget on.
5. **Serve the best model** — the winner from tuning gets wrapped for inference.

## Results

Log-RMSE scores per model (initial screen and post-tuning) are in the notebook — see the comparison table/section for the full breakdown.

## Running it

```bash
pip install -r requirements.txt
jupyter notebook house_prices.ipynb
```

Data comes from the [Kaggle competition page](https://www.kaggle.com/c/house-prices-advanced-regression-techniques/data) — download `train.csv` and `test.csv` into a `data/` folder before running.

## Stack

pandas, numpy, scikit-learn, XGBoost, LightGBM, CatBoost, matplotlib/seaborn for EDA

## Status

Model comparison and tuning are done. Next up is finalizing the serving/inference path for the best-performing model.