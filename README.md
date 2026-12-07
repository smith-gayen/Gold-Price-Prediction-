# Gold Price Prediction

A Streamlit dashboard that forecasts the **next-day gold close** from daily OHLCV
(open, high, low, close, volume) plus 1-day lags. Models predict the next-day
**log-return**, then the price is reconstructed as `close * exp(return)`, which
avoids the trend-extrapolation failure of modelling the price level directly.

- **Data:** [`isaaclopgu/gold-historical-data-daily-updated`](https://www.kaggle.com/datasets/isaaclopgu/gold-historical-data-daily-updated) (`Gold_Spot_historical_data.csv`), bundled under `data/`
- **Models:** Ridge (scaled), Random Forest, Gradient Boosting
- **Best model:** selected automatically by lowest RMSE on a chronological 80/20 split
- **Honest evaluation:** compared against a naive persistence baseline, with MAE, return R² and directional accuracy reported

## Project structure

```
app.py                        # Streamlit app (main entry point)
requirements.txt              # Python dependencies
.streamlit/config.toml        # UI theme / server config
data/Gold_Spot_historical_data.csv
```

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

The bundled CSV in `data/` is used first. If it is missing, the app downloads the
dataset via `kagglehub` (public dataset, no credentials needed) or you can upload
a CSV from the sidebar.

## Deploy on Streamlit Community Cloud

1. Push this repository to GitHub.
2. Go to <https://share.streamlit.io> → **New app**.
3. Choose the repo/branch and set **Main file path** to `app.py`.
4. Click **Deploy**. Dependencies install from `requirements.txt`.

> The bundled dataset means the app works even if Kaggle is unreachable at runtime.
