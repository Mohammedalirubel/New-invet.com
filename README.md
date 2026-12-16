# DSE AI Stock Agent

Ready-to-run package with bundled historical data (up to 252 observations per share).

## Run

```bash
pip install -r requirements.txt
streamlit run app.py
```

For Streamlit Community Cloud upload the extracted files to GitHub, preserving models/ and data/, and select app.py as entry point.

## Model limitations
The supplied models actually use seven features, not the 69 listed in the original metadata. The app uses the model feature names directly. Each model contains only one or two trees. Prediction calls were tested on eligible rows, but accuracy and full browser UI were not validated. Prices end 2025-04-08; no live feed. EPS availability dates are assumed, dividend percentages are reported, not verified paid cash dividends. Moving averages and P/E are display-only. Date forecasts approximate trading sessions, excluding Fridays and Saturdays but not holidays. Only load trusted pickle files.
