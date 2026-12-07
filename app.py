"""Gold Price Prediction Dashboard (Streamlit).

Predicts next-day gold close using same-day macro/market features plus their
1-day lags. Data source: kavyadhyani/gold-price-drivers-daily-macro-data.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

DATASET_HANDLE = "kavyadhyani/gold-price-drivers-daily-macro-data"
CSV_NAME = "gold_drivers_daily.csv"
TEST_FRACTION = 0.20

st.set_page_config(
    page_title="Gold Price Prediction Dashboard",
    page_icon="🏆",
    layout="wide",
)


# --------------------------------------------------------------------------- #
# Data loading
# --------------------------------------------------------------------------- #
def _local_csv() -> Path | None:
    """Return a local copy of the dataset if one exists next to app.py."""
    here = Path(__file__).resolve().parent
    for candidate in [here / CSV_NAME, *here.rglob(CSV_NAME)]:
        if candidate.exists():
            return candidate
    return None


@st.cache_data(show_spinner="Downloading dataset from Kaggle...")
def _download_csv() -> str:
    import kagglehub

    dataset_path = kagglehub.dataset_download(DATASET_HANDLE)
    matches = list(Path(dataset_path).rglob(CSV_NAME))
    if not matches:
        raise FileNotFoundError(f"{CSV_NAME} not found in {dataset_path}")
    return str(matches[0])


def load_raw_data(uploaded) -> tuple[pd.DataFrame, str]:
    if uploaded is not None:
        return pd.read_csv(uploaded), "uploaded file"
    local = _local_csv()
    if local is not None:
        return pd.read_csv(local), str(local)
    return pd.read_csv(_download_csv()), "Kaggle Hub"


# --------------------------------------------------------------------------- #
# Cleaning, feature engineering and training (cached)
# --------------------------------------------------------------------------- #
@st.cache_resource(show_spinner="Cleaning data, engineering features and training models...")
def build_pipeline(df: pd.DataFrame) -> dict:
    df = df.copy()

    date_col = next((c for c in df.columns if "date" in c.lower()), None)
    if date_col:
        df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
        df = df.sort_values(date_col).reset_index(drop=True)

    df = df.drop_duplicates().ffill().dropna().reset_index(drop=True)

    target_col = next(
        (c for c in df.columns if "gold" in c.lower() and "close" in c.lower()),
        None,
    )
    if target_col is None:
        target_col = next(c for c in df.columns if "gold" in c.lower())

    feature_cols = [
        c for c in df.select_dtypes(include=[np.number]).columns if c != target_col
    ]

    model_df = df.copy()
    model_df["target_next_close"] = model_df[target_col].shift(-1)
    for c in feature_cols:
        model_df[f"{c}_lag1"] = model_df[c].shift(1)
    model_df = model_df.dropna().reset_index(drop=True)

    all_feature_cols = feature_cols + [f"{c}_lag1" for c in feature_cols]
    X = model_df[all_feature_cols].astype(float)
    y = model_df["target_next_close"].astype(float)

    split_idx = int(len(X) * (1 - TEST_FRACTION))
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

    models = {
        "Ridge (scaled)": Pipeline(
            [("scaler", StandardScaler()), ("ridge", Ridge(alpha=1.0, random_state=42))]
        ),
        "RandomForest": RandomForestRegressor(
            n_estimators=400, max_depth=8, min_samples_leaf=5, n_jobs=-1, random_state=42
        ),
        "GradientBoosting": GradientBoostingRegressor(
            n_estimators=400, learning_rate=0.03, max_depth=3, random_state=42
        ),
    }

    results = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        results[name] = {
            "model": model,
            "preds": preds,
            "MAE": mean_absolute_error(y_test, preds),
            "RMSE": float(np.sqrt(mean_squared_error(y_test, preds))),
            "R2": r2_score(y_test, preds),
        }

    best_name = min(results, key=lambda k: results[k]["RMSE"])
    best_model = results[best_name]["model"]

    test_dates = None
    if date_col:
        test_dates = model_df[date_col].iloc[split_idx:].reset_index(drop=True)

    return {
        "clean_df": df,
        "model_df": model_df,
        "feature_cols": feature_cols,
        "all_feature_cols": all_feature_cols,
        "target_col": target_col,
        "date_col": date_col,
        "split_idx": split_idx,
        "y_test": y_test.reset_index(drop=True),
        "test_dates": test_dates,
        "results": results,
        "best_name": best_name,
        "best_model": best_model,
        "n_rows": len(df),
        "n_features": len(all_feature_cols),
    }


def predict_next_close(df: pd.DataFrame, feature_cols: list[str], model) -> float | None:
    if len(df) < 2:
        return None
    last, prev = df.iloc[-1], df.iloc[-2]
    row = {c: float(last[c]) for c in feature_cols}
    row.update({f"{c}_lag1": float(prev[c]) for c in feature_cols})
    order = feature_cols + [f"{c}_lag1" for c in feature_cols]
    X_new = pd.DataFrame([row], columns=order).astype(float)
    return float(model.predict(X_new)[0])


# --------------------------------------------------------------------------- #
# Sidebar
# --------------------------------------------------------------------------- #
st.sidebar.title("Configuration")
uploaded = st.sidebar.file_uploader(
    f"Upload {CSV_NAME} (optional)", type=["csv"]
)

try:
    raw_df, source = load_raw_data(uploaded)
except Exception as exc:  # noqa: BLE001
    st.error(
        "Could not load the dataset. Upload the CSV from the sidebar, or make "
        f"sure internet/Kaggle access is available.\n\nDetails: `{exc}`"
    )
    st.stop()

if raw_df.empty:
    st.error("The dataset is empty.")
    st.stop()

try:
    res = build_pipeline(raw_df)
except Exception as exc:  # noqa: BLE001
    st.error(f"Failed to build the model pipeline: `{exc}`")
    st.stop()

model_names = list(res["results"].keys())
selected = st.sidebar.selectbox(
    "Model", model_names, index=model_names.index(res["best_name"])
)
selected_res = res["results"][selected]

st.sidebar.caption(f"Data source: {source}")
st.sidebar.metric(
    "Best model by RMSE", res["best_name"], f"RMSE {res['results'][res['best_name']]['RMSE']:,.2f}"
)


# --------------------------------------------------------------------------- #
# Header
# --------------------------------------------------------------------------- #
st.title("🏆 Gold Price Prediction & Macro Drivers Dashboard")
st.write(
    "Predicting the next-day gold close using same-day macro/market features "
    "plus their 1-day lags (no lookahead bias)."
)

split_idx = res["split_idx"]
c1, c2, c3, c4 = st.columns(4)
c1.metric("Rows (clean)", f"{res['n_rows']:,}")
c2.metric("Features", f"{res['n_features']}")
c3.metric("Train / Test", f"{split_idx:,} / {len(res['y_test']):,}")
c4.metric("Target", res["target_col"])

st.subheader("Model Performance")
metrics_df = pd.DataFrame(
    {
        "Model": list(res["results"]),
        "MAE ($)": [r["MAE"] for r in res["results"].values()],
        "RMSE ($)": [r["RMSE"] for r in res["results"].values()],
        "R² Score": [r["R2"] for r in res["results"].values()],
    }
)
st.dataframe(
    metrics_df.style.background_gradient(
        subset=["MAE ($)", "RMSE ($)"], cmap="YlOrRd"
    ).format({"MAE ($)": "{:,.2f}", "RMSE ($)": "{:,.2f}", "R² Score": "{:.4f}"}),
    hide_index=True,
)

# --------------------------------------------------------------------------- #
# Next-day prediction
# --------------------------------------------------------------------------- #
st.subheader("Next-Day Prediction")
clean_df = res["clean_df"]
last_close = float(clean_df[res["target_col"]].iloc[-1])
last_date = clean_df[res["date_col"]].iloc[-1] if res["date_col"] else None
pred_value = predict_next_close(clean_df, res["feature_cols"], selected_res["model"])

p1, p2, p3 = st.columns(3)
last_date_str = str(pd.Timestamp(last_date).date()) if last_date is not None else "n/a"
p1.markdown(f"**Last observation**  \n#### {last_date_str}")
p2.metric("Last known close", f"${last_close:,.2f}")
if pred_value is not None:
    p3.metric(
        "Predicted next close", f"${pred_value:,.2f}", f"{pred_value - last_close:+,.2f}"
    )

# --------------------------------------------------------------------------- #
# Charts
# --------------------------------------------------------------------------- #
st.subheader("Actual vs. Predicted (Test Set)")
fig, ax = plt.subplots(figsize=(12, 4.5))
x_axis = res["test_dates"] if res["test_dates"] is not None else np.arange(len(res["y_test"]))
ax.plot(x_axis, res["y_test"].values, label="Actual next-day close", color="black", lw=1.5)
ax.plot(x_axis, selected_res["preds"], label=f"Predicted ({selected})", color="tab:orange", lw=1.2)
ax.set_title(f"Gold Next-Day Close: Actual vs Predicted ({selected})")
ax.set_xlabel("Date" if res["test_dates"] is not None else "Test-set index")
ax.set_ylabel("Gold close price")
ax.legend()
ax.grid(alpha=0.3)
fig.tight_layout()
st.pyplot(fig)
plt.close(fig)

col_left, col_right = st.columns(2)

with col_left:
    st.subheader("Feature Importance (GradientBoosting)")
    try:
        gb_model = res["results"]["GradientBoosting"]["model"]
        importances = pd.Series(
            gb_model.feature_importances_, index=res["all_feature_cols"]
        ).sort_values(ascending=False).head(15)
        fig_imp, ax_imp = plt.subplots(figsize=(7, 5))
        ax_imp.barh(importances.index[::-1], importances.values[::-1], color="tab:green")
        ax_imp.set_xlabel("Relative importance")
        ax_imp.grid(alpha=0.3, axis="x")
        fig_imp.tight_layout()
        st.pyplot(fig_imp)
        plt.close(fig_imp)
    except Exception as exc:  # noqa: BLE001
        st.info(f"Feature importance unavailable: {exc}")

with col_right:
    st.subheader(f"Residuals vs. Predicted ({selected})")
    residuals = res["y_test"].values - selected_res["preds"]
    fig_res, ax_res = plt.subplots(figsize=(7, 5))
    ax_res.scatter(selected_res["preds"], residuals, s=12, alpha=0.6)
    ax_res.axhline(0, color="red", linestyle="--")
    ax_res.set_xlabel("Predicted close")
    ax_res.set_ylabel("Residual (actual − predicted)")
    ax_res.grid(alpha=0.3)
    fig_res.tight_layout()
    st.pyplot(fig_res)
    plt.close(fig_res)

with st.expander("Preview cleaned dataset"):
    st.dataframe(clean_df.tail(50))

# --------------------------------------------------------------------------- #
# Download test predictions
# --------------------------------------------------------------------------- #
pred_export = pd.DataFrame(
    {
        "target_next_close": res["y_test"].values,
        "predicted": selected_res["preds"],
    }
)
if res["test_dates"] is not None:
    pred_export.insert(0, "date", res["test_dates"].values)
st.download_button(
    "Download test-set predictions (CSV)",
    pred_export.to_csv(index=False).encode("utf-8"),
    file_name="gold_test_predictions.csv",
    mime="text/csv",
)

st.caption("Built with Streamlit · scikit-learn · KaggleHub")
