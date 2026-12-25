"""Chronological, leakage-resistant supervised forecasting windows."""
from dataclasses import dataclass
import numpy as np
import pandas as pd

HISTORY = 168
HORIZON = 24

@dataclass(frozen=True)
class Windows:
    x: np.ndarray
    y: np.ndarray
    calendar: np.ndarray
    starts: pd.DatetimeIndex

def calendar_features(starts: pd.DatetimeIndex) -> np.ndarray:
    # Deterministic UTC calendar information known at forecast time.
    dow = starts.dayofweek.to_numpy()
    dy = starts.dayofyear.to_numpy()
    hr = starts.hour.to_numpy()
    return np.column_stack([np.eye(7)[dow], np.sin(2*np.pi*dy/365.25),
        np.cos(2*np.pi*dy/365.25), np.sin(2*np.pi*hr/24), np.cos(2*np.pi*hr/24)]).astype(np.float32)

def make_windows(s: pd.Series, stride: int = 24) -> Windows:
    """Each origin uses exactly the 168 previous hours, predicts next 24."""
    if stride < 1:
        raise ValueError("stride must be positive")
    if not isinstance(s.index, pd.DatetimeIndex) or s.index.tz is None:
        raise ValueError("Need a timezone-aware hourly index")
    if len(s) < HISTORY + HORIZON or not (np.diff(s.index.asi8) == 3600*10**9).all():
        raise ValueError("Need at least 192 regularly spaced hourly observations")
    vals = s.to_numpy(dtype=np.float64)
    valid = [i for i in range(HISTORY, len(vals)-HORIZON+1, stride)
             if np.isfinite(vals[i-HISTORY:i+HORIZON]).all()]
    if not valid:
        raise ValueError("No complete windows")
    starts = s.index[valid]
    x = np.stack([vals[i-HISTORY:i] for i in valid])
    y = np.stack([vals[i:i+HORIZON] for i in valid])
    return Windows(x, y, calendar_features(starts), starts)

def split_masks(w: Windows, val_start: pd.Timestamp, test_start: pd.Timestamp):
    if not val_start < test_start:
        raise ValueError("Invalid chronological boundaries")
    end = w.starts + pd.Timedelta(hours=HORIZON-1)
    masks = (end < val_start,
             (w.starts >= val_start) & (end < test_start),
             w.starts >= test_start)
    if any(not m.any() for m in masks):
        raise ValueError("Each partition must contain complete forecast windows")
    return masks

def naive(x: np.ndarray, period: int) -> np.ndarray:
    if period < HORIZON or period > x.shape[1]:
        raise ValueError("Period must be between horizon and lookback")
    return x[:, -period:-period+HORIZON] if period > HORIZON else x[:, -HORIZON:]
