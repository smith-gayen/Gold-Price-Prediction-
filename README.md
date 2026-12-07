# Gold Price Prediction

A Streamlit dashboard that shows the **current (latest close) price** and a
**tomorrow close forecast** for gold. Models predict the next-day **log-return**
from daily OHLCV (open, high, low, close, volume) plus 1-day lags, then the
price is reconstructed as `close * exp(return)`, which avoids the
trend-extrapolation failure of modelling the price level directly.

**Live data:** daily COMEX gold futures (`GC=F`, USD per troy ounce) from Yahoo
Finance's public chart endpoint — ~5 years of OHLCV, refreshed every 30 minutes.
No API key required. You can optionally upload a CSV (`Date, Open, High, Low,
Close, Volume`) to use instead.

**Display currency:** a sidebar toggle switches between **USD per troy ounce**
(default) and **INR per 10 grams**. INR values are derived using a live USD→INR
rate (cached 6h, with an offline fallback), and the rate used is shown in the
sidebar.

- **Models:** Ridge (scaled), Random Forest, Gradient Boosting
- **Best model:** selected automatically by lowest RMSE on a chronological 80/20 split
- **Honest evaluation:** compared against a naive persistence baseline, with MAE, return R² and directional accuracy reported

## Project structure

```
app.py                  # Streamlit app (main entry point)
requirements.txt        # Python dependencies
.streamlit/config.toml  # UI theme / server config
```

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

On startup the app fetches live data from Yahoo Finance. With no outbound
internet, enable the optional CSV upload in the sidebar instead.

## Deploy on Streamlit Community Cloud

1. Push this repository to GitHub.
2. Go to <https://share.streamlit.io> → **New app**.
3. Choose the repo/branch and set **Main file path** to `app.py`.
4. Click **Deploy**. Dependencies install from `requirements.txt`.

> The Yahoo endpoint needs outbound internet.
