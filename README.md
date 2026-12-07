# Gold Price Prediction

A Streamlit dashboard that shows the **current (latest close) price** and a
**tomorrow close forecast** for gold. Models predict the next-day **log-return**
from daily OHLCV (open, high, low, close, volume) plus 1-day lags, then the
price is reconstructed as `close * exp(return)`, which avoids the
trend-extrapolation failure of modelling the price level directly.

Two selectable, **separately modelled** data sources (different markets/units):

| Source | Units | Kaggle |
|---|---|---|
| Gold spot (daily, 2000–2025) | USD per troy ounce | [`isaaclopgu/gold-historical-data-daily-updated`](https://www.kaggle.com/datasets/isaaclopgu/gold-historical-data-daily-updated) |
| Gold price (daily, 2014–2026) | INR per 10 grams | [`nisargchodavadiya/daily-gold-price-20152021-time-series`](https://www.kaggle.com/datasets/nisargchodavadiya/daily-gold-price-20152021-time-series) |

The app defaults to the source with the **most recent** observation. Bundled
copies of both CSVs live under `data/`.

- **Models:** Ridge (scaled), Random Forest, Gradient Boosting
- **Best model:** selected automatically by lowest RMSE on a chronological 80/20 split
- **Honest evaluation:** compared against a naive persistence baseline, with MAE, return R² and directional accuracy reported

## Project structure

```
app.py                        # Streamlit app (main entry point)
requirements.txt              # Python dependencies
.streamlit/config.toml        # UI theme / server config
data/Gold_Spot_historical_data.csv
data/Gold_Price.csv
```

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

The bundled CSVs in `data/` are used first. If a file is missing, the app
downloads it via `kagglehub` (public datasets, no credentials needed) or you can
upload a CSV from the sidebar.

## Deploy on Streamlit Community Cloud

1. Push this repository to GitHub.
2. Go to <https://share.streamlit.io> → **New app**.
3. Choose the repo/branch and set **Main file path** to `app.py`.
4. Click **Deploy**. Dependencies install from `requirements.txt`.

> The bundled datasets mean the app works even if Kaggle is unreachable at runtime.
