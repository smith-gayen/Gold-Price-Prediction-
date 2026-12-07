# Gold Price Prediction

A Streamlit dashboard that predicts the **next-day gold close** using same-day
macro/market drivers plus their 1-day lags (no lookahead bias).

- **Data:** [`kavyadhyani/gold-price-drivers-daily-macro-data`](https://www.kaggle.com/datasets/kavyadhyani/gold-price-drivers-daily-macro-data) (`gold_drivers_daily.csv`)
- **Models:** Ridge (scaled), Random Forest, Gradient Boosting
- **Best model:** selected automatically by lowest RMSE on a chronological 80/20 split

## Project structure

```
app.py                 # Streamlit app (main entry point)
requirements.txt       # Python dependencies
.streamlit/config.toml # UI theme / server config
```

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

The dataset is downloaded automatically via `kagglehub` on first run (public
dataset, no credentials needed). You can also upload `gold_drivers_daily.csv`
from the sidebar to run fully offline.

## Deploy on Streamlit Community Cloud

1. Push this repository to GitHub.
2. Go to <https://share.streamlit.io> → **New app**.
3. Choose the repo/branch and set **Main file path** to `app.py`.
4. Click **Deploy**. Dependencies install from `requirements.txt`.

> If the Kaggle download is blocked in your environment, upload the CSV from the
> sidebar, or commit `gold_drivers_daily.csv` next to `app.py` and it will be
> picked up automatically.
