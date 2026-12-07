"""Gold Price Prediction Dashboard (Streamlit).

Shows the current (latest close) price and a tomorrow close forecast. Models
forecast the next-day log-return from daily OHLCV plus 1-day lags, then the
price is reconstructed as close * exp(predicted_return). This avoids the trend
extrapolation failure that price-level targets cause for tree models.

Primary data: live daily COMEX gold futures (GC=F, USD/oz) from Yahoo Finance,
refreshed every 30 min. If the API is unreachable it falls back to the bundled
nisargchodavadiya/daily-gold-price-20152021-time-series copy (INR per 10g) under
data/. Display currency toggles between USD/oz (default) and INR/10g using a
live USD→INR rate.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

DATA_DIR = Path(__file__).resolve().parent / "data"
TEST_FRACTION = 0.20
GOLD = "#d4af37"
GOLD_TOKENS = ("gold", "gld", "gdx", "record")
MAX_DRIVER_SLIDERS = 6
PLOT_TEMPLATE = "plotly_dark"
DRIVER_LABELS = {
    "Open": "Open price",
    "High": "High price",
    "Low": "Low price",
    "Close": "Close price",
    "Volume": "Volume",
}

# Dataset is quoted in INR per 10 grams; 1 troy ounce = 31.1034768 grams.
DATASET_GRAMS = 10.0
TROY_OUNCE_GRAMS = 31.1034768
FALLBACK_USD_INR = 88.0

SOURCE = {
    "handle": "nisargchodavadiya/daily-gold-price-20152021-time-series",
    "file": "Gold_Price.csv",
    "symbol": "₹",
    "unit": "INR per 10 grams",
}


def _friendly(col: str) -> str:
    return DRIVER_LABELS.get(col, col.replace("_", " ").title())


st.set_page_config(
    page_title="Gold Price Prediction Dashboard",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container { padding-top: 2rem; padding-bottom: 3rem; }
    div[data-testid="stMetric"] {
        border-left: 3px solid #d4af37;
        padding: 6px 0 6px 14px;
    }
    div[data-testid="stMetricLabel"] { color: #b7bdc9; }
    </style>
    """,
    unsafe_allow_html=True,
)


# --------------------------------------------------------------------------- #
# Data loading
# --------------------------------------------------------------------------- #
def _local_csv(filename: str) -> Path | None:
    candidates = [DATA_DIR / filename, Path(__file__).resolve().parent / filename]
    candidates += list(Path(__file__).resolve().parent.rglob(filename))
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


@st.cache_data(show_spinner="Downloading dataset from Kaggle...")
def _download_csv(handle: str, filename: str) -> str:
    import kagglehub

    dataset_path = kagglehub.dataset_download(handle)
    matches = list(Path(dataset_path).rglob(filename))
    if not matches:
        raise FileNotFoundError(f"{filename} not found in {dataset_path}")
    return str(matches[0])


def _normalize_schema(df: pd.DataFrame) -> pd.DataFrame:
    """Map varied dataset schemas onto a common Date/OHLCV layout."""
    df = df.copy()
    if "Close" not in df.columns and "Price" in df.columns:
        df = df.rename(columns={"Price": "Close"})
    return df


@st.cache_data(ttl=21_600, show_spinner=False)
def _usd_inr_rate() -> tuple[float, str]:
    """Live USD->INR rate (cached 6h) with an offline fallback."""
    try:
        import json
        import urllib.request

        request = urllib.request.Request(
            "https://open.er-api.com/v6/latest/USD",
            headers={"User-Agent": "gold-price-dashboard"},
        )
        with urllib.request.urlopen(request, timeout=6) as response:
            payload = json.load(response)
        rate = float(payload["rates"]["INR"])
        if rate > 0:
            return rate, "live"
    except Exception:  # noqa: BLE001
        pass
    return FALLBACK_USD_INR, "approx. (offline)"


def _convert_prices(df: pd.DataFrame, factor: float) -> pd.DataFrame:
    """Scale OHLC price columns by ``factor`` (1.0 leaves them unchanged)."""
    if factor == 1.0:
        return df
    out = df.copy()
    for col in ("Open", "High", "Low", "Close", "Price"):
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce") * factor
    return out


@st.cache_data(ttl=1_800, show_spinner="Fetching live gold prices from Yahoo Finance...")
def _fetch_live_gold(period: str = "5y") -> pd.DataFrame:
    """Daily COMEX gold futures (GC=F) OHLCV in USD per troy ounce via Yahoo."""
    import json
    import urllib.request

    url = (
        "https://query1.finance.yahoo.com/v8/finance/chart/GC=F"
        f"?range={period}&interval=1d"
    )
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(request, timeout=15) as response:
        payload = json.load(response)

    result = payload["chart"]["result"][0]
    timestamps = result["timestamp"]
    quote = result["indicators"]["quote"][0]
    volume = quote.get("volume") or [0] * len(timestamps)

    df = pd.DataFrame(
        {
            "Date": pd.to_datetime(timestamps, unit="s", utc=True)
            .tz_convert(None)
            .normalize(),
            "Open": quote["open"],
            "High": quote["high"],
            "Low": quote["low"],
            "Close": quote["close"],
            "Volume": volume,
        }
    )
    df["Volume"] = pd.to_numeric(df["Volume"], errors="coerce").fillna(0)
    df = (
        df.dropna(subset=["Open", "High", "Low", "Close"])
        .drop_duplicates(subset=["Date"])
        .reset_index(drop=True)
    )
    if len(df) < 120:
        raise ValueError(f"Only {len(df)} live rows returned; using bundled dataset")
    return df


def load_raw_data(uploaded) -> tuple[pd.DataFrame, str]:
    if uploaded is not None:
        return _normalize_schema(pd.read_csv(uploaded)), "uploaded file"
    local = _local_csv(SOURCE["file"])
    if local is not None:
        return _normalize_schema(pd.read_csv(local)), f"bundled ({local.name})"
    return (
        _normalize_schema(pd.read_csv(_download_csv(SOURCE["handle"], SOURCE["file"]))),
        "Kaggle Hub",
    )


# --------------------------------------------------------------------------- #
# Cleaning, feature engineering and training (cached per feature-set mode)
# --------------------------------------------------------------------------- #
def _is_gold_derived(col: str) -> bool:
    return any(token in col.lower() for token in GOLD_TOKENS)


def _price_metrics(
    actual_price: np.ndarray,
    pred_price: np.ndarray,
    actual_ret: np.ndarray | None = None,
    pred_ret: np.ndarray | None = None,
) -> dict:
    metrics = {
        "MAE": float(mean_absolute_error(actual_price, pred_price)),
        "RMSE": float(np.sqrt(mean_squared_error(actual_price, pred_price))),
        "R2": float(r2_score(actual_price, pred_price)),
        "dir": None,
        "ret_r2": None,
    }
    if actual_ret is not None and pred_ret is not None:
        metrics["dir"] = float(np.mean(np.sign(pred_ret) == np.sign(actual_ret)))
        metrics["ret_r2"] = float(r2_score(actual_ret, pred_ret))
    return metrics


@st.cache_resource(show_spinner="Training models — first run takes ~30s...")
def build_pipeline(df: pd.DataFrame) -> dict:
    df = df.copy()

    date_col = next((c for c in df.columns if "date" in c.lower()), None)
    if date_col:
        parsed = pd.to_datetime(df[date_col], errors="coerce", utc=True)
        df[date_col] = parsed.dt.tz_localize(None)
        df = df.sort_values(date_col).reset_index(drop=True)

    df = df.drop_duplicates().ffill().dropna().reset_index(drop=True)

    target_col = next((c for c in df.columns if c.lower() == "close"), None)
    if target_col is None:
        target_col = next(
            (c for c in df.columns if "gold" in c.lower() and "close" in c.lower()),
            None,
        )
    if target_col is None:
        target_col = next(c for c in df.columns if "gold" in c.lower())

    numeric = list(df.select_dtypes(include=[np.number]).columns)
    feature_cols = [c for c in numeric if c != target_col]

    model_df = df.copy()
    model_df["next_close"] = model_df[target_col].shift(-1)
    model_df["next_logret"] = np.log(model_df["next_close"] / model_df[target_col])
    for c in feature_cols:
        model_df[f"{c}_lag1"] = model_df[c].shift(1)
    model_df = model_df.dropna().reset_index(drop=True)

    all_feature_cols = feature_cols + [f"{c}_lag1" for c in feature_cols]
    X = model_df[all_feature_cols].astype(float)
    y_ret = model_df["next_logret"].astype(float)

    split_idx = int(len(X) * (1 - TEST_FRACTION))
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_ret_train, y_ret_test = y_ret.iloc[:split_idx], y_ret.iloc[split_idx:]

    today_close_test = model_df[target_col].iloc[split_idx:].to_numpy(dtype=float)
    actual_price_test = model_df["next_close"].iloc[split_idx:].to_numpy(dtype=float)
    actual_ret_test = y_ret_test.to_numpy(dtype=float)

    models = {
        "Ridge (scaled)": Pipeline(
            [("scaler", StandardScaler()), ("ridge", Ridge(alpha=1.0, random_state=42))]
        ),
        "RandomForest": RandomForestRegressor(
            n_estimators=300, max_depth=8, min_samples_leaf=5, n_jobs=-1, random_state=42
        ),
        "GradientBoosting": GradientBoostingRegressor(
            n_estimators=300, learning_rate=0.05, max_depth=3, random_state=42
        ),
    }

    results: dict[str, dict] = {}
    for name, model in models.items():
        model.fit(X_train, y_ret_train)
        pred_ret = model.predict(X_test)
        pred_price = today_close_test * np.exp(pred_ret)
        results[name] = {
            "model": model,
            "pred_ret": np.asarray(pred_ret),
            "preds": pred_price,
            **_price_metrics(actual_price_test, pred_price, actual_ret_test, pred_ret),
        }

    baseline = {
        "preds": today_close_test,
        **_price_metrics(actual_price_test, today_close_test),
    }

    best_name = min(results, key=lambda k: results[k]["RMSE"])
    gb_model = results["GradientBoosting"]["model"]
    importance = pd.Series(
        gb_model.feature_importances_, index=all_feature_cols
    ).sort_values(ascending=False)

    test_dates = (
        model_df[date_col].iloc[split_idx:].reset_index(drop=True)
        if date_col
        else None
    )

    return {
        "clean_df": df,
        "model_df": model_df,
        "feature_cols": feature_cols,
        "all_feature_cols": all_feature_cols,
        "target_col": target_col,
        "date_col": date_col,
        "split_idx": split_idx,
        "actual_price_test": actual_price_test,
        "test_dates": test_dates,
        "results": results,
        "baseline": baseline,
        "best_name": best_name,
        "importance": importance,
        "n_rows": len(df),
        "n_features": len(all_feature_cols),
        "date_min": df[date_col].min() if date_col else None,
        "date_max": df[date_col].max() if date_col else None,
    }


def _feature_row(
    df: pd.DataFrame,
    feature_cols: list[str],
    overrides: dict[str, float] | None = None,
) -> pd.DataFrame:
    """Build a single model-ready feature row from the latest observation."""
    last, prev = df.iloc[-1], df.iloc[-2]
    row = {c: float(last[c]) for c in feature_cols}
    if overrides:
        row.update({k: float(v) for k, v in overrides.items() if k in row})
    row.update({f"{c}_lag1": float(prev[c]) for c in feature_cols})
    order = feature_cols + [f"{c}_lag1" for c in feature_cols]
    return pd.DataFrame([row], columns=order).astype(float)


def _forecast_prices(models: dict, X_row: pd.DataFrame, last_close: float) -> dict[str, float]:
    """Per-model next-day price forecast (return -> price)."""
    return {
        name: float(last_close * np.exp(res["model"].predict(X_row)[0]))
        for name, res in models.items()
    }


def _macro_driver_candidates(res: dict) -> list[str]:
    """Top non-gold, non-lag features by tree importance (what-if sliders)."""
    imp = res["importance"]
    feature_set = set(res["feature_cols"])
    picks = []
    for name in imp.index:
        if name.endswith("_lag1") or name not in feature_set:
            continue
        if _is_gold_derived(name):
            continue
        picks.append(name)
        if len(picks) >= MAX_DRIVER_SLIDERS:
            break
    return picks


# --------------------------------------------------------------------------- #
# Sidebar
# --------------------------------------------------------------------------- #
st.sidebar.title("Configuration")
_currency = st.sidebar.radio(
    "Display currency",
    ["USD ($)", "INR (₹)"],
    index=0,
    help="Live data is quoted in USD per troy ounce; INR is derived using a live "
    "USD→INR rate. The fallback dataset is quoted in INR per 10 g.",
)
if _currency.startswith("USD"):
    CURRENCY = "$"
    UNIT = "USD per troy ounce"
    display_unit = "usd_oz"
else:
    CURRENCY = "₹"
    UNIT = "INR per 10 grams"
    display_unit = "inr_10g"
MAE_COL = f"MAE ({CURRENCY})"
RMSE_COL = f"RMSE ({CURRENCY})"


def _money(x: float) -> str:
    return f"{CURRENCY}{x:,.2f}"


_use_live = st.sidebar.checkbox(
    "Use live gold price (Yahoo Finance)",
    value=True,
    help="Daily COMEX gold futures (GC=F, USD/oz), refreshed every 30 min. "
    "Falls back to the bundled dataset if the API is unreachable.",
)
uploaded = st.sidebar.file_uploader(
    "Upload a CSV (optional) — replaces the dataset", type=["csv"]
)

live_error = None
try:
    if uploaded is not None:
        raw_df, source = load_raw_data(uploaded)
        base_unit = "inr_10g"
    elif _use_live:
        try:
            raw_df = _fetch_live_gold()
            source = "Live — Yahoo Finance (GC=F)"
            base_unit = "usd_oz"
        except Exception as exc:  # noqa: BLE001
            live_error = exc
            raw_df, source = load_raw_data(None)
            source = f"{source} (live unavailable)"
            base_unit = "inr_10g"
    else:
        raw_df, source = load_raw_data(None)
        base_unit = "inr_10g"
except Exception as exc:  # noqa: BLE001
    st.error(
        "Could not load gold data. Enable live data, upload a CSV from the "
        f"sidebar, or check internet / Kaggle access.\n\nDetails: `{exc}`"
    )
    if st.button("Retry loading data"):
        st.rerun()
    st.stop()

# Convert loaded prices into the selected display currency/unit before modelling,
# so every KPI, chart and download is consistent with the chosen currency.
if base_unit == display_unit:
    _usd_inr = None
    _display_factor = 1.0
else:
    _usd_inr, _fx_source = _usd_inr_rate()
    if display_unit == "usd_oz":
        _display_factor = TROY_OUNCE_GRAMS / DATASET_GRAMS / _usd_inr
    else:
        _display_factor = _usd_inr * DATASET_GRAMS / TROY_OUNCE_GRAMS
raw_df = _convert_prices(raw_df, _display_factor)

if raw_df.empty:
    st.error("The dataset is empty. Upload a CSV with a 'Date' and 'Close' column.")
    if st.button("Retry loading data"):
        st.rerun()
    st.stop()

try:
    res = build_pipeline(raw_df)
except Exception as exc:  # noqa: BLE001
    st.error(f"Failed to build the model pipeline: `{exc}`")
    if st.button("Retry"):
        st.rerun()
    st.stop()

if res["n_rows"] < 60:
    st.error(
        f"Only {res['n_rows']} usable rows after cleaning — at least 60 are "
        "needed to train and evaluate a model. Check the date and close columns."
    )
    st.stop()

model_names = list(res["results"].keys())
selected = st.sidebar.selectbox(
    "Model",
    model_names,
    index=model_names.index(res["best_name"]),
    help="Best model by test RMSE is selected by default.",
)
selected_res = res["results"][selected]

st.sidebar.divider()
st.sidebar.caption(f"Data source: {source}")
st.sidebar.caption(f"Units: {UNIT}")
if _usd_inr is not None:
    st.sidebar.caption(f"FX: 1 USD = ₹{_usd_inr:,.2f} ({_fx_source})")
if live_error is not None:
    st.sidebar.caption(f"Live data unavailable ({type(live_error).__name__}); using bundled fallback.")
st.sidebar.caption(
    f"{res['n_rows']:,} rows · {res['n_features']} features · "
    f"best: {res['best_name']}"
)

clean_df = res["clean_df"]
feature_cols = res["feature_cols"]
target_col = res["target_col"]
last_close = float(clean_df[target_col].iloc[-1])
last_date = clean_df[res["date_col"]].iloc[-1] if res["date_col"] else None

X_latest = _feature_row(clean_df, feature_cols)
forecasts = _forecast_prices(res["results"], X_latest, last_close)
best_forecast = forecasts[res["best_name"]]
best_res = res["results"][res["best_name"]]
best_rmse = best_res["RMSE"]
best_mae = best_res["MAE"]
naive_rmse = res["baseline"]["RMSE"]
skill = 1 - best_rmse / naive_rmse if naive_rmse else 0.0


# --------------------------------------------------------------------------- #
# Header + KPI row
# --------------------------------------------------------------------------- #
st.title("Gold Price Prediction")
st.caption(
    f"Current price and tomorrow's close forecast · {UNIT} · "
    "models predict next-day returns, then reconstruct the price."
)

k1, k2, k3, k4 = st.columns(4)
date_range = ""
if res["date_min"] is not None:
    date_range = f"{res['date_min']:%b %Y} – {res['date_max']:%b %Y}"
k1.metric(
    "Current price (last close)",
    _money(last_close),
    help=f"Most recent close. Data range: {date_range}" if date_range else None,
)
k2.metric(
    f"Tomorrow forecast ({res['best_name']})",
    _money(best_forecast),
    f"{best_forecast - last_close:+,.2f} vs today",
    help="Best model by test RMSE. Delta is the predicted change from the last close.",
)
k3.metric(
    "Typical error (MAE)",
    f"±{_money(best_mae)}",
    help="Average absolute miss of the best model on the held-out test set. "
    "Treat the forecast as a range, not an exact price.",
)
k4.metric(
    "vs simple baseline",
    f"{skill * 100:+.1f}%",
    help="RMSE improvement over persistence (predict tomorrow = today). "
    "Near 0% means the model barely beats simply carrying today's price forward.",
)

if abs(skill) < 0.05:
    st.warning(
        "This model performs close to a naive persistence baseline. Daily gold "
        "returns are extremely hard to predict — use the forecast as a "
        "reference range, not a precise target."
    )

tabs = st.tabs(["Overview", "Forecast Lab", "Models", "Drivers", "Data"])


# --------------------------------------------------------------------------- #
# Overview
# --------------------------------------------------------------------------- #
with tabs[0]:
    left, right = st.columns([2, 1])

    with left:
        st.subheader("Gold price history")
        hist = clean_df[[res["date_col"], target_col]].dropna()
        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=hist[res["date_col"]],
                y=hist[target_col],
                name="Gold close",
                line=dict(color=GOLD, width=1.6),
            )
        )
        for window in (50, 200):
            ma_col = f"gold_ma_{window}"
            if ma_col in clean_df.columns:
                ma_values = clean_df[ma_col]
            else:
                ma_values = clean_df[target_col].rolling(window).mean()
            fig.add_trace(
                go.Scatter(
                    x=clean_df[res["date_col"]],
                    y=ma_values,
                    name=f"MA {window}",
                    line=dict(width=1),
                )
            )
        fig.update_layout(
            template=PLOT_TEMPLATE,
            height=420,
            margin=dict(l=10, r=10, t=10, b=10),
            legend=dict(orientation="h", yanchor="bottom", y=1.0),
            xaxis=dict(rangeslider=dict(visible=True)),
        )
        st.plotly_chart(fig)

    with right:
        st.subheader("Latest forecast")
        st.metric(
            f"{res['best_name']} forecast",
            _money(best_forecast),
            f"{best_forecast - last_close:+,.2f} vs today",
        )
        st.caption(
            f"Typical error ±{_money(best_mae)}. Per-model tomorrow calls below."
        )
        st.dataframe(
            pd.DataFrame(
                {
                    "Model": list(forecasts),
                    f"Forecast ({CURRENCY})": [_money(v) for v in forecasts.values()],
                }
            ),
            hide_index=True,
        )
        if last_date is not None:
            st.caption(f"Based on data through {pd.Timestamp(last_date):%Y-%m-%d}")

        st.subheader("Dataset")
        d1, d2 = st.columns(2)
        d1.metric("Rows", f"{res['n_rows']:,}")
        d2.metric("Features", f"{res['n_features']}")
        st.caption(
            "Target: next-day gold log-return (price reconstructed). Features: "
            "same-day OHLCV plus 1-day lags."
        )


# --------------------------------------------------------------------------- #
# Forecast Lab (what-if)
# --------------------------------------------------------------------------- #
with tabs[1]:
    st.subheader("What-if forecast lab")
    st.caption(
        "Move today's inputs to see how the selected model's next-day forecast "
        "changes. Yesterday's values stay fixed as the 1-day lag."
    )
    drivers = _macro_driver_candidates(res)
    overrides: dict[str, float] = {}

    if drivers:
        reset_col, note_col = st.columns([1, 3])
        with reset_col:
            if st.button("Reset to latest", width="stretch"):
                for c in drivers:
                    st.session_state[f"scenario_{c}"] = float(clean_df[c].iloc[-1])
                st.rerun()
        with note_col:
            st.caption("Defaults show the most recent actual values.")

        cols = st.columns(2)
        for i, col in enumerate(drivers):
            series = clean_df[col].dropna()
            lo, hi = float(series.min()), float(series.max())
            last_val = float(clean_df[col].iloc[-1])
            if hi <= lo:
                continue
            last_val = min(max(last_val, lo), hi)
            step = max((hi - lo) / 200.0, 1e-6)
            fmt = "%.0f" if hi >= 1000 else ("%.2f" if hi >= 10 else "%.4f")
            with cols[i % 2]:
                overrides[col] = st.slider(
                    _friendly(col),
                    min_value=lo,
                    max_value=hi,
                    value=last_val,
                    step=step,
                    format=fmt,
                    key=f"scenario_{col}",
                    help=f"Latest actual: {clean_df[col].iloc[-1]:,.2f}",
                )

    X_scenario = _feature_row(clean_df, feature_cols, overrides)
    base_pred = forecasts[selected]
    scenario_ret = float(res["results"][selected]["model"].predict(X_scenario)[0])
    scenario_pred = float(last_close * np.exp(scenario_ret))
    pct_change = (scenario_pred - base_pred) / base_pred * 100 if base_pred else 0.0

    s1, s2, s3 = st.columns(3)
    s1.metric(
        "Base forecast",
        _money(base_pred),
        f"today {_money(last_close)}",
        help="Selected model's forecast with the latest actual inputs.",
    )
    s2.metric(
        "Scenario forecast",
        _money(scenario_pred),
        f"{scenario_pred - base_pred:+,.2f} ({pct_change:+.2f}%) vs base",
        help="Forecast after applying your adjusted inputs.",
    )
    s3.metric("Model", selected, help="Change the model in the sidebar.")

    if overrides:
        st.write("**Scenario inputs vs latest actuals**")
        comp = pd.DataFrame(
            {
                "Input": [_friendly(c) for c in overrides],
                "Latest actual": [float(clean_df[c].iloc[-1]) for c in overrides],
                "Scenario": list(overrides.values()),
            }
        )
        comp["Δ"] = comp["Scenario"] - comp["Latest actual"]
        st.dataframe(
            comp.style.format(
                {"Latest actual": "{:,.2f}", "Scenario": "{:,.2f}", "Δ": "{:+,.2f}"}
            ),
            hide_index=True,
        )
    else:
        st.info("No adjustable inputs available for this feature set.")


# --------------------------------------------------------------------------- #
# Models
# --------------------------------------------------------------------------- #
with tabs[2]:
    st.subheader("Model performance (chronological 80/20 split)")
    rows = [
        {
            "Model": name,
            MAE_COL: r["MAE"],
            RMSE_COL: r["RMSE"],
            "Price R²": r["R2"],
            "Return R²": r["ret_r2"],
            "Dir. acc.": r["dir"],
        }
        for name, r in res["results"].items()
    ]
    rows.append(
        {
            "Model": "Naive (persistence)",
            MAE_COL: res["baseline"]["MAE"],
            RMSE_COL: res["baseline"]["RMSE"],
            "Price R²": res["baseline"]["R2"],
            "Return R²": None,
            "Dir. acc.": None,
        }
    )
    metrics_df = pd.DataFrame(rows)
    st.dataframe(
        metrics_df.style.background_gradient(subset=[MAE_COL, RMSE_COL], cmap="YlOrRd")
        .format(
            {
                MAE_COL: "{:,.2f}",
                RMSE_COL: "{:,.2f}",
                "Price R²": "{:.4f}",
                "Return R²": "{:.5f}",
                "Dir. acc.": "{:.1%}",
            },
            na_rep="—",
        ),
        hide_index=True,
        width="stretch",
    )
    st.caption(
        "Price R² is inflated by persistence (tomorrow ≈ today), so compare each "
        "model to the naive row. Return R² and direction accuracy show genuine "
        "skill; daily returns are hard to predict. "
        f"Best model vs naive: {skill * 100:+.1f}% RMSE."
    )

    rmse_fig = px.bar(
        metrics_df,
        x="Model",
        y=RMSE_COL,
        color="Model",
        template=PLOT_TEMPLATE,
        title="RMSE by model (lower is better)",
    )
    rmse_fig.update_layout(showlegend=False, height=320, margin=dict(l=10, r=10, t=50, b=10))
    st.plotly_chart(rmse_fig)

    st.subheader(f"Actual vs predicted — {selected}")
    x_axis = res["test_dates"] if res["test_dates"] is not None else np.arange(
        len(res["actual_price_test"])
    )
    avp = go.Figure()
    avp.add_trace(
        go.Scatter(
            x=x_axis,
            y=res["actual_price_test"],
            name="Actual next close",
            line=dict(color="#e6e6e6", width=1.5),
        )
    )
    avp.add_trace(
        go.Scatter(
            x=x_axis,
            y=selected_res["preds"],
            name=f"Predicted ({selected})",
            line=dict(color=GOLD, width=1.3),
        )
    )
    avp.update_layout(
        template=PLOT_TEMPLATE,
        height=420,
        margin=dict(l=10, r=10, t=10, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.0),
    )
    st.plotly_chart(avp)

    r1, r2 = st.columns(2)
    residuals = res["actual_price_test"] - selected_res["preds"]
    with r1:
        resid_fig = px.scatter(
            x=selected_res["preds"],
            y=residuals,
            template=PLOT_TEMPLATE,
            labels={"x": "Predicted close", "y": "Residual"},
            title="Residuals vs predicted",
            opacity=0.55,
        )
        resid_fig.add_hline(y=0, line_dash="dash", line_color="red")
        resid_fig.update_layout(height=340, margin=dict(l=10, r=10, t=50, b=10))
        st.plotly_chart(resid_fig)
    with r2:
        hist_fig = px.histogram(
            x=residuals,
            nbins=40,
            template=PLOT_TEMPLATE,
            title="Residual distribution",
            labels={"x": "Residual", "count": "Count"},
        )
        hist_fig.update_layout(height=340, margin=dict(l=10, r=10, t=50, b=10), showlegend=False)
        st.plotly_chart(hist_fig)


# --------------------------------------------------------------------------- #
# Drivers
# --------------------------------------------------------------------------- #
with tabs[3]:
    st.subheader("Top feature importances (Gradient Boosting)")
    top_imp = res["importance"].head(15).sort_values()
    imp_fig = go.Figure(
        go.Bar(x=top_imp.values, y=top_imp.index, orientation="h", marker_color=GOLD)
    )
    imp_fig.update_layout(
        template=PLOT_TEMPLATE,
        height=460,
        margin=dict(l=10, r=10, t=10, b=10),
        xaxis_title="Relative importance",
    )
    st.plotly_chart(imp_fig)

    st.subheader("Correlation with next-day log-return")
    macro_cols = [c for c in feature_cols if not _is_gold_derived(c)]
    if macro_cols:
        corr_target = res["model_df"][macro_cols + ["next_logret"]].corr()
        top_cols = (
            corr_target["next_logret"].abs().sort_values(ascending=False).head(12).index
        )
        corr = res["model_df"][list(top_cols)].corr()
        heat = px.imshow(
            corr,
            text_auto=".2f",
            aspect="auto",
            template=PLOT_TEMPLATE,
            color_continuous_scale="RdBu",
            zmin=-1,
            zmax=1,
            title="Correlation heatmap (top drivers)",
        )
        heat.update_layout(height=520, margin=dict(l=10, r=10, t=50, b=10))
        st.plotly_chart(heat)
    else:
        st.info("No price drivers available in this feature set.")


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
with tabs[4]:
    st.subheader("Cleaned dataset (most recent rows)")
    st.dataframe(clean_df.tail(100), hide_index=True, width="stretch")

    c1, c2 = st.columns(2)
    c1.download_button(
        "Download cleaned dataset (CSV)",
        clean_df.to_csv(index=False).encode("utf-8"),
        file_name="gold_clean.csv",
        mime="text/csv",
        width="stretch",
    )
    pred_export = pd.DataFrame(
        {
            "actual_next_close": res["actual_price_test"],
            "predicted_next_close": selected_res["preds"],
        }
    )
    if res["test_dates"] is not None:
        pred_export.insert(0, "date", res["test_dates"].values)
    c2.download_button(
        "Download test predictions (CSV)",
        pred_export.to_csv(index=False).encode("utf-8"),
        file_name="gold_test_predictions.csv",
        mime="text/csv",
        width="stretch",
    )

    with st.expander("Column summary"):
        st.dataframe(clean_df.describe(include="all").transpose(), width="stretch")

st.caption("Built with Streamlit · scikit-learn · Plotly · KaggleHub data")
