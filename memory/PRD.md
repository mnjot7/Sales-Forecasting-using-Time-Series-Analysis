# PRD — Forecastly: Sales Time-Series Forecasting

## Problem Statement (original)
> Sales Forecasting using Time Series Analysis
> language python
> Deployment: streamlit
> Model saving: pickle
> add effects and horizontal navigation
> user have to upload their data

## User choices (captured on 2026-02)
- Deployment: **Streamlit** (single-file Python app)
- Model: **Prophet** (Meta) exclusively
- Data format: **User uploads CSV / XLSX / TSV; columns mapped in-UI** (defaults to `date`, `sales`)
- Extras: full defaults — pickle export, interactive chart, MAE/RMSE/MAPE, horizontal top nav with effects

## Architecture
- **Frontend + backend in one**: Streamlit app at `/app/streamlit_app/app.py` served on port 3000 by supervisor.
- **Model**: `prophet` fitted on user data.
- **Persistence**: `pickle.dump` on `st.download_button` → `.pkl`.
- **Charts**: Plotly interactive (actual + forecast + confidence band + components).
- **Nav**: `streamlit-option-menu` for horizontal navigation with hover, focus and selected animations.
- **Design system**:
  - Palette: warm cream (`#FBF5EC`) + terracotta (`#FF6E4A`) + deep navy (`#0F1B2D`) — no purple/violet gradients, no dark-on-dark.
  - Fonts: `Bricolage Grotesque` (headings/body), `JetBrains Mono` (labels).
  - Effects: glass-morphism cards (backdrop-filter), grain overlay (SVG turbulence), pulsing brand dot, `fadeUp` / `slideDown` keyframes, hover lifts.

## Users / personas
- **Sales analyst** — uploads historical sales, tweaks horizon/seasonality, exports forecast for a stakeholder deck.
- **Data/ML engineer** — downloads the trained `.pkl` to serve elsewhere or automate scheduled forecasting.
- **Founder / operator** — quick "load sample → forecast" tour to understand demand trends.

## Core requirements (static)
- Users MUST upload their own data (CSV / TSV / XLSX). Sample data provided for demo.
- Column mapping (date & value) is user-driven after upload with smart heuristic defaults.
- The trained model MUST be downloadable as `.pkl`.
- Horizontal navigation with visible motion/effects is required.

## What's been implemented (2026-02)
- `/app/streamlit_app/app.py` — single-file app with 6 horizontally-navigable pages:
  Home · Upload · Configure · Forecast · Model · About.
- Sample-data generator (2 years of daily sales with trend + weekly + yearly + noise).
- Upload with CSV / TSV / XLSX auto-detection + preview + missing-value KPI.
- Configure: date / value column selects, Daily / Weekly / Monthly resample, aggregation function, prepared-series line chart, series-length + start + end KPIs.
- Forecast: horizon slider, additive/multiplicative seasonality, confidence interval slider, yearly/weekly/daily seasonality toggles, MAE / RMSE / MAPE KPIs, actual+forecast Plotly chart with confidence band and forecast-start divider, component charts (trend / weekly / yearly), forecast table + CSV download.
- Model: `.pkl` download of the fitted Prophet object + re-upload of a previously-saved `.pkl`.
- About: usage guide.
- Custom global CSS: grain overlay, glass cards, animated pill buttons, keyframe entrances.
- Supervisor updated: `/etc/supervisor/conf.d/supervisord.conf` frontend program now runs `streamlit run …` instead of `yarn start`.

## Prioritized backlog

### P1 (recommended next)
- Multi-series forecasting (SKU / region column) — group by + per-group Prophet.
- Holiday / event effects — allow user to upload a holidays CSV and pass to Prophet.
- Cross-validation via `prophet.diagnostics.cross_validation` for out-of-sample metrics.

### P2
- Anomaly detection on residuals (highlight days where actual falls outside confidence).
- Auto model tuning (grid-search `changepoint_prior_scale` / `seasonality_prior_scale`).
- Export a shareable PDF report (forecast plot + metrics + tail table).

### P3
- Persist uploaded datasets & forecasts per user session in MongoDB (already available in this env).
- Auth-gated multi-user workspaces.

## Next tasks
1. Validate the app in production preview (done — screenshots captured).
2. Await user feedback on the design / feature set.
3. Consider adding multi-series (P1) next.
