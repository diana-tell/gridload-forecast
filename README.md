# GridLoad Forecast ⚡

A reproducible research toolkit for **short-term electrical load forecasting in power systems**. Compare classical time-series baselines and neural sequence models on a consistent, chronological backtest.

This project is an early-stage academic research prototype, not a deployed grid-control system. The initial implementation was developed with AI assistance and tested locally. It is designed to make forecasting experiments easy to reproduce and inspect.

## What is included

- Real hourly electricity load from the ENTSO-E Transparency Platform via the versioned [Open Power System Data (OPSD) time-series package](https://doi.org/10.25832/time_series/2020-10-06).
- Predictions for the next **24 hours** from the previous **168 hours** of observed load.
- Daily and weekly seasonal-naive baselines, regularized linear regression (Ridge), and optional two-layer LSTM and GRU networks.
- Time-based training, validation and test sets; targets cannot cross partition boundaries.
- MAE, RMSE and WAPE, plus a per-horizon error report and forecast visualizations.
- Unit tests for timestamp integrity, forecast windows, leakage boundaries, metrics, and neural-model execution.

## Quick start

Requires Python 3.12. In a terminal (Windows/macOS/Linux):

```sh
git clone https://github.com/diana-tell/gridload-forecast.git
cd gridload-forecast
python -m venv .venv
```

Activate the environment: `.venv\Scripts\activate` (Windows PowerShell: `.\.venv\Scripts\Activate.ps1`) or `source .venv/bin/activate` (macOS/Linux).

```sh
python -m pip install -r requirements.txt
python -m gridload fetch
python -m gridload benchmark
python -m unittest discover -p "test_*.py" -v
```

The fetch step downloads the approximately 124 MiB original CSV and stores only the selected Germany load series locally. No API token or paid service is needed. The baseline run does not require a GPU.

For LSTM/GRU (CPU example):

```sh
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.7.1
python -m gridload benchmark --neural --epochs 20 --out results
```

For macOS install `torch==2.7.1` using the normal PyPI index. The neural model uses deterministic seeds and CPU execution; small numerical differences across systems are possible.

## Experiment design

| Step | Specification |
|---|---|
| Target | Hourly electricity load in MW, Germany |
| Inputs | Past 168 hours, UTC weekday and cyclical calendar features |
| Output | Direct forecast, 24 hourly values |
| Training | Forecast targets before 2018-01-01 UTC |
| Validation | Targets in 2018; determines neural early stopping |
| Test | Targets from 2019-01-01 UTC onward |
| Forecast origins | Every 24 hours |
| Normalization | Mean and standard deviation from training period only |
| Missing observations | Exclude incomplete windows; do not fill from future values |

The test is a rolling-origin backtest: each forecast can use previously observed actuals, but not its own future targets. All models are assessed on identical windows and horizons. The network predicts a correction to the weekly seasonal baseline.

## Initial results

On 638 held-out daily forecast origins (15,312 target hours), the LSTM reached **1,295 MW MAE / 2.37% WAPE**, compared with **1,347 MW MAE / 2.46% WAPE** for Ridge and **2,416 MW MAE / 4.41% WAPE** for the weekly baseline. Ridge still had the lowest RMSE. See the [full experiment and limitations](RESULTS.md).

![Error by forecast horizon](horizon.png)

 Re-running creates `metrics.csv`, `metrics_by_horizon.csv`, `run.json` (configuration and validation curves), `forecast.png` and `horizon.png`. The raw data and forecast plot are not distributed in this repository; retrieve the data from the original provider and check its reuse terms.

## Data source and license

Open Power System Data. 2020. *Data Package Time series*. Version 2020-10-06. <https://doi.org/10.25832/time_series/2020-10-06>. Primary source: ENTSO-E Transparency Platform.

The original dataset is fetched by the user; its rights and terms remain with its respective providers. The MIT license covers this project's original software, not third-party data. See [methodology](METHODOLOGY.md).

## Roadmap

- Validate on additional power systems, including Kazakhstan when suitable openly licensed hourly data are available.
- Add forecast-time weather covariates and public holidays.
- Add uncertainty intervals and calibration tests.
- Evaluate multiple historical validation periods and quantify performance on unusual demand periods.

Contributions are welcome: please include the data source, chronological split, baseline comparison and a reproducible test for each new model or data adapter. See [CONTRIBUTING.md](CONTRIBUTING.md).
