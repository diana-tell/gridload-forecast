# Methodology and limitations

## Research question

Can neural sequence models improve 24-hour electricity-load forecasts relative to simple daily/weekly patterns and regularized linear regression?

## Evaluation protocol

The hourly UTC timestamp marks the start of the interval. An origin is the first hour being predicted. The history contains the 168 preceding observed hours. The forecast origin uses no actual load at or after that first predicted hour. This assumes past load has already been published without delay; real operational data latency should be assessed before deployment.

The daily baseline copies the previous day, and the weekly baseline copies the corresponding hours one week earlier. Ridge uses the same lag vector and known calendar features. Each recurrent encoder processes the lag sequence, then uses its final hidden state, prior day/week patterns, and known calendar features to predict corrections to the weekly profile for all 24 future hours. It uses two recurrent layers, a 64-unit nonlinear head, AdamW, and L1 training loss. Training stops after five non-improving validation epochs and restores the best validation checkpoint.

Use a fixed chronological split and compute training-only normalization. A test target cannot appear in any training or validation target. Historical test observations may appear in the input of later test forecasts, as they would in a rolling evaluation. All models use exactly the same complete windows. Excluding incomplete windows limits evaluation to observed periods; if missingness is substantial, report it.

- **MAE (MW):** mean absolute error.
- **RMSE (MW):** root mean squared error, emphasizing large errors.
- **WAPE (%):** sum of absolute errors divided by the sum of absolute actual load, multiplied by 100.

This is descriptive evaluation on one historical test split, not proof of generalization or operational benefit. No measured cost savings, adoption, or production deployment are claimed. Calendar features are UTC, not local daylight-saving time. No realized weather or generation values are used. For future work, use only covariates available when a forecast is issued.

## Source provenance

Version: OPSD 2020-10-06, field DE_load_actual_entsoe_transparency. The downloaded data are never committed to Git. The fetcher records a SHA-256 hash of the extracted CSV for reproducibility; consult the provider's data terms before redistributing or repurposing it. Dataset documentation: https://data.open-power-system-data.org/time_series/2020-10-06.
