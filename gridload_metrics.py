"""Forecast errors in MW, plus scale-free WAPE."""
import numpy as np

def metrics(actual, predicted):
    y = np.asarray(actual, dtype=float)
    p = np.asarray(predicted, dtype=float)
    if y.shape != p.shape or not y.size or not np.isfinite(y).all() or not np.isfinite(p).all():
        raise ValueError("Expected equally shaped finite arrays")
    e = p-y
    denom = np.abs(y).sum()
    return {"mae_mw": float(np.abs(e).mean()), "rmse_mw": float(np.sqrt(np.mean(e**2))),
            "wape_pct": float(100*np.abs(e).sum()/denom) if denom else None}
