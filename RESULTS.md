# First historical benchmark

**Dataset:** Germany aggregated hourly load, OPSD time-series v2020-10-06 (ENTSO-E).  
**Run:** seed 42, max 20 epochs per recurrent model, Python 3.12, PyTorch 2.7.1 CPU.  
**Data:** 50,401 hourly timestamps, 1 missing/nonpositive value; 1,088 training, 364 validation and 638 held-out forecast origins (15,312 hourly test targets with the default daily stride).

| Model | MAE (MW) | RMSE (MW) | WAPE (%) |
|---|---:|---:|---:|
| Daily seasonal naive | 4,342.22 | 6,623.53 | 7.93 |
| Weekly seasonal naive | 2,416.50 | 4,186.09 | 4.41 |
| Ridge | 1,347.08 | **2,123.60** | 2.46 |
| LSTM | **1,295.46** | 2,201.14 | **2.37** |
| GRU | 1,300.35 | 2,208.98 | 2.38 |

![MAE by horizon](horizon.png)

On this particular split, LSTM reduced MAE by approximately 3.8% relative to Ridge. Ridge had the best RMSE. This matters: the neural model did not win on every metric, so the results do not establish universal superiority. Neither test performance nor software tests establish suitability for real power-grid operation.

The per-horizon CSV and the run configuration are retained for verification. The data and a short prediction plot are generated locally by the CLI, not redistributed here.
