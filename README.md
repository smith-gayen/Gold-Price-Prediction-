# Gold Price Prediction

A Streamlit dashboard that shows the **current (latest close) price** and a
**tomorrow close forecast** for gold. Models predict the next-day **log-return**
from daily OHLCV (open, high, low, close, volume) plus 1-day lags, then the
price is reconstructed as `close * exp(return)`, which avoids the
trend-extrapolation failure of modelling the price level directly.

**Live data (default):** daily COMEX gold futures (`GC=F`, USD per troy ounce)
from Yahoo Finance's public chart endpoint — ~5 years of OHLCV, refreshed every
30 minutes. No API key required. Toggle it off (or if the request fails) to use
the bundled fallback.

**Fallback dataset:** [`nisargchodavadiya/daily-gold-price-20152021-time-series`](https://www.kaggle.com/datasets/nisargchodavadiya/daily-gold-price-20152021-time-series)
(INR per 10 grams, updated through 2026), bundled at `data/Gold_Price.csv`. Used
automatically if the live API is unreachable.

**Display currency:** a sidebar toggle switches between **USD per troy ounce**
(default) and **INR per 10 grams**. Whatever the source, prices are converted
using a live USD→INR rate (cached 6h, with an offline fallback) and shown in the
selected currency; the rate used is displayed in the sidebar.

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

On startup the app fetches live data from Yahoo Finance. If that fails (no
internet or rate-limited), it uses the bundled CSV in `data/`; if the CSV is also
missing it downloads via `kagglehub`, or you can upload a CSV from the sidebar.

## Deploy on Streamlit Community Cloud

1. Push this repository to GitHub.
2. Go to <https://share.streamlit.io> → **New app**.
3. Choose the repo/branch and set **Main file path** to `app.py`.
4. Click **Deploy**. Dependencies install from `requirements.txt`.

> The Yahoo endpoint needs outbound internet; the bundled dataset keeps the app
> working if it is unreachable or rate-limited at runtime.
