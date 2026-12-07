# Gold Price Prediction

A Streamlit dashboard that shows the **current (latest close) price** and a
**tomorrow close forecast** for gold. Models predict the next-day **log-return**
from daily OHLCV (open, high, low, close, volume) plus 1-day lags, then the
price is reconstructed as `close * exp(return)`, which avoids the
trend-extrapolation failure of modelling the price level directly.

**Dataset:** [`nisargchodavadiya/daily-gold-price-20152021-time-series`](https://www.kaggle.com/datasets/nisargchodavadiya/daily-gold-price-20152021-time-series)
(INR per 10 grams, updated through 2026). A bundled copy lives at
`data/Gold_Price.csv`.

**Display currency:** a sidebar toggle switches between **USD per troy ounce**
(default) and **INR per 10 grams**. USD values are converted from the INR
dataset using a live USD→INR rate (cached 6h, with an offline fallback), and the
rate used is shown in the sidebar.

- **Models:** Ridge (scaled), Random Forest, Gradient Boosting
- **Best model:** selected automatically by lowest RMSE on a chronological 80/20 split
- **Honest evaluation:** compared against a naive persistence baseline, with MAE, return R² and directional accuracy reported

## Project structure

```
app.py                  # Streamlit app (main entry point)
requirements.txt        # Python dependencies
.streamlit/config.toml  # UI theme / server config
data/Gold_Price.csv     # bundled dataset
```

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

The bundled CSV in `data/` is used first. If it is missing, the app downloads it
via `kagglehub` (public dataset, no credentials needed) or you can upload a CSV
from the sidebar.

## Deploy on Streamlit Community Cloud

1. Push this repository to GitHub.
2. Go to <https://share.streamlit.io> → **New app**.
3. Choose the repo/branch and set **Main file path** to `app.py`.
4. Click **Deploy**. Dependencies install from `requirements.txt`.

> The bundled dataset means the app works even if Kaggle is unreachable at runtime.
