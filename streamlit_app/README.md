# Forecastly — Sales Time-Series Forecasting (Streamlit + Prophet)

A single-file **Streamlit** app that lets any user upload their sales history and get an interactive Prophet-powered forecast, with an option to download the trained model as a `.pkl`.

## Features

- Horizontal top navigation (`streamlit-option-menu`) with animated effects
- Warm cream + terracotta design, grain overlay, glass-morphism cards
- Upload CSV / TSV / XLSX or load bundled sample data
- Column mapping (date column, sales column) after upload
- Aggregate to Daily / Weekly / Monthly with sum / mean / etc.
- Prophet forecasting with tunable horizon, seasonality mode & interval
- Interactive Plotly chart with actual + forecast + confidence band
- Components chart (trend / weekly / yearly)
- Metrics: MAE, RMSE, MAPE (in-sample)
- Download forecast as CSV and model as `.pkl`
- Reload an existing `.pkl` back into the app

## Running

```bash
pip install -r streamlit_app/requirements.txt
streamlit run streamlit_app/app.py --server.port=3000 --server.address=0.0.0.0
```

In this environment the app is served automatically by supervisor on port `3000`.

## Data format

Any file with:
- a date column (any format pandas can parse)
- a numeric sales / revenue / quantity column

Example:

```
date,sales
2023-01-01,1204.55
2023-01-02,987.20
...
```
