"""
Inflation forecasting: Machine Learning vs Econometric Models (India)
--------------------------------------------------------------------
What this script does:
- Expects a CSV file named `india_macro_20y.csv` in the same folder with at least these columns:
    DATE (YYYY-MM-DD), INFLATION (CPI YoY), FX_RESERVES, IMPORTS, EXPORTS, REPO_RATE, INDPROD
- Converts DATE to datetime, sorts by time, and uses a rolling/time-series split.
- Creates lag features and growth rates, trains:
    - RandomForestRegressor
    - GradientBoostingRegressor
    - KNeighborsRegressor
    - OLS Multiple Regression
    - ARIMA (on the INFLATION series)
- Compares models using MAE, RMSE, MAPE.
- Prints feature importances and identifies the rank of FX_RESERVES in Random Forest.

Notes:
- Install required packages: scikit-learn, pandas, numpy, statsmodels, xgboost (optional), matplotlib
- If you want XGBoost, set USE_XGB=True and install xgboost.
"""

import warnings
warnings.filterwarnings("ignore")

import os
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error
from statsmodels.tsa.arima.model import ARIMA
import statsmodels.api as sm

# --------- CONFIG ----------
DATA_FILE = "india_macro_20y.csv"   # <-- expected input file (user should provide)
DATE_COL = "DATE"
TARGET = "INFLATION"                # CPI YoY (target)
FREQ = "M"                          # monthly data assumed; if quarterly use 'Q'
TEST_SIZE_MONTHS = 24               # last N months used for test
LAGS = [1, 3, 12]                   # lags to create for all numeric features
USE_XGB = False                     # set True if xgboost is installed and you want to use it
RANDOM_STATE = 42

# --------- HELPERS -----------
def load_data(path):
    df = pd.read_csv(path)
    df[DATE_COL] = pd.to_datetime(df[DATE_COL])
    df = df.sort_values(DATE_COL).set_index(DATE_COL)
    return df

def create_lags_and_features(df, lags=LAGS, dropna=True):
    df_feat = df.copy()
    numeric_cols = df_feat.select_dtypes(include=[np.number]).columns.tolist()
    numeric_cols = [c for c in numeric_cols if c != TARGET]

    # create lags for all numeric variables (including target optionally)
    for col in numeric_cols + [TARGET]:
        for lag in lags:
            df_feat[f"{col}_L{lag}"] = df_feat[col].shift(lag)

    # create % changes (monthly or period)
    for col in numeric_cols:
        df_feat[f"{col}_pctchg_1"] = df_feat[col].pct_change(periods=1)
        df_feat[f"{col}_pctchg_12"] = df_feat[col].pct_change(periods=12)

    if dropna:
        df_feat = df_feat.dropna()

    return df_feat

def train_test_split_timewise(df, test_size_months=TEST_SIZE_MONTHS):
    # test set = last test_size_months observations
    if test_size_months <= 0:
        raise ValueError("test_size_months must be > 0")
    split_idx = -test_size_months
    train = df.iloc[:split_idx]
    test = df.iloc[split_idx:]
    return train, test

def evaluate(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    # Avoid division by zero in MAPE
    mape = np.mean(np.abs((y_true - y_pred) / np.where(y_true==0, np.finfo(float).eps, y_true))) * 100
    return {"MAE": mae, "RMSE": rmse, "MAPE(%)": mape}

# --------- MAIN PIPELINE ----------
def main():
    if not os.path.exists(DATA_FILE):
        raise FileNotFoundError(f"Expected data file '{DATA_FILE}' in working directory. Please provide it.")

    # Load
    df = load_data(DATA_FILE)
    required_cols = {TARGET, "FX_RESERVES", "IMPORTS", "EXPORTS", "REPO_RATE", "INDPROD"}
    if not required_cols.issubset(set(df.columns)):
        missing = required_cols - set(df.columns)
        raise ValueError(f"Missing required columns in data: {missing}")

    print(f"Loaded data from {DATA_FILE} with {len(df)} rows (from {df.index.min().date()} to {df.index.max().date()}).")

    # Feature engineering
    df_feat = create_lags_and_features(df, lags=LAGS, dropna=True)
    print(f"After lag creation and cleaning: {len(df_feat)} rows, {df_feat.shape[1]} columns.")

    # Train/test split
    train, test = train_test_split_timewise(df_feat, test_size_months=TEST_SIZE_MONTHS)
    X_train = train.drop(columns=[TARGET])
    y_train = train[TARGET]
    X_test = test.drop(columns=[TARGET])
    y_test = test[TARGET]

    print(f"Train rows: {len(X_train)}, Test rows: {len(X_test)}")

    # Scaling (for KNN and models where scaling helps)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    results = {}

    # 1) Multiple Regression (OLS)
    try:
        ols = LinearRegression()
        ols.fit(X_train_scaled, y_train)
        y_pred_ols = ols.predict(X_test_scaled)
        results["OLS"] = evaluate(y_test, y_pred_ols)
        print("OLS done.")
    except Exception as e:
        print("OLS failed:", e)

    # 2) Random Forest
    rf = RandomForestRegressor(n_estimators=200, random_state=RANDOM_STATE)
    rf.fit(X_train, y_train)  # tree-based models don't need scaled inputs
    y_pred_rf = rf.predict(X_test)
    results["RandomForest"] = evaluate(y_test, y_pred_rf)
    print("Random Forest done.")

    # 3) Gradient Boosting (sklearn)
    gb = GradientBoostingRegressor(n_estimators=200, random_state=RANDOM_STATE)
    gb.fit(X_train, y_train)
    y_pred_gb = gb.predict(X_test)
    results["GradientBoosting"] = evaluate(y_test, y_pred_gb)
    print("Gradient Boosting done.")

    # Optional: XGBoost if requested & available
    if USE_XGB:
        try:
            from xgboost import XGBRegressor
            xgb = XGBRegressor(n_estimators=200, random_state=RANDOM_STATE, verbosity=0)
            xgb.fit(X_train, y_train)
            y_pred_xgb = xgb.predict(X_test)
            results["XGBoost"] = evaluate(y_test, y_pred_xgb)
            print("XGBoost done.")
        except Exception as e:
            print("XGBoost not available or failed:", e)

    # 4) KNN
    knn = KNeighborsRegressor(n_neighbors=5)
    knn.fit(X_train_scaled, y_train)
    y_pred_knn = knn.predict(X_test_scaled)
    results["KNN"] = evaluate(y_test, y_pred_knn)
    print("KNN done.")

    # 5) ARIMA (univariate on INFLATION). Use train's TARGET series for fit and forecast len(test)
    try:
        # Determine simple ARIMA order with AIC search (small search to save time)
        best_aic = np.inf
        best_order = None
        y_train_series = y_train.dropna()
        for p in range(0, 3):
            for d in range(0, 2):
                for q in range(0, 3):
                    try:
                        model = ARIMA(y_train_series, order=(p,d,q))
                        res = model.fit()
                        if res.aic < best_aic:
                            best_aic = res.aic
                            best_order = (p,d,q)
                    except Exception:
                        continue
        if best_order is None:
            raise RuntimeError("ARIMA grid search failed to find a model.")
        print(f"Selected ARIMA order {best_order} by AIC.")
        arima_model = ARIMA(y_train_series, order=best_order).fit()
        arima_forecast = arima_model.forecast(steps=len(y_test))
        results["ARIMA"] = evaluate(y_test, arima_forecast)
        print("ARIMA done.")
    except Exception as e:
        print("ARIMA failed:", e)

    # Summary of results
    print("\n=== Model Performance (Test set) ===")
    for m, metrics in results.items():
        print(f"\nModel: {m}")
        for k, v in metrics.items():
            print(f"  {k}: {v:.4f}")

    # Feature importance from Random Forest
    feat_importances = pd.Series(rf.feature_importances_, index=X_train.columns).sort_values(ascending=False)
    print("\nTop 15 feature importances (Random Forest):")
    print(feat_importances.head(15).to_string())

    # Rank of FX_RESERVES (including its lags)
    fx_related = [c for c in feat_importances.index if "FX_RESERVES" in c]
    fx_rank = [feat_importances.index.get_loc(c) + 1 for c in fx_related]  # 1-based ranks
    if fx_related:
        print(f"\nFX_RESERVES related features found: {fx_related}")
        print(f"Ranks (1 = most important): {fx_rank}")
        # Provide a concise statement: best FX-related rank
        print(f"Best (highest) FX_RESERVES feature rank: {min(fx_rank)}")
    else:
        print("\nNo FX_RESERVES features found in trained Random Forest (check column names).")

    # Save predictions to CSV
    preds_df = pd.DataFrame({
        "y_true": y_test,
        "OLS_pred": y_pred_ols if "OLS" in locals() else np.nan,
        "RF_pred": y_pred_rf,
        "GB_pred": y_pred_gb,
        "KNN_pred": y_pred_knn,
        "ARIMA_pred": arima_forecast if 'arima_forecast' in locals() else np.nan
    }, index=y_test.index)
    preds_df.to_csv("inflation_forecast_predictions.csv")
    print("\nSaved predictions to inflation_forecast_predictions.csv")

    # Save feature importances
    feat_importances.to_csv("rf_feature_importances.csv")
    print("Saved RF feature importances to rf_feature_importances.csv")

    # Save results summary
    res_summary = pd.DataFrame(results).T
    res_summary.to_csv("model_performance_summary.csv")
    print("Saved model_performance_summary.csv")

if __name__ == "__main__":
    main()
