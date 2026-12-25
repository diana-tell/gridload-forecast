import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from gridload_data import load_hourly
from gridload_metrics import metrics
from gridload_windows import make_windows, split_masks, naive

class WindowTests(unittest.TestCase):
    def setUp(self):
        self.index = pd.date_range("2020-01-01", periods=24*35, freq="h", tz="UTC")
        self.s = pd.Series(np.arange(len(self.index))+1.,index=self.index)
    def test_exact_history_and_target(self):
        w=make_windows(self.s)
        np.testing.assert_array_equal(w.x[0], self.s.iloc[:168])
        np.testing.assert_array_equal(w.y[0], self.s.iloc[168:192])
        self.assertEqual(w.starts[0],self.index[168])
    def test_baselines_only_history(self):
        w=make_windows(self.s)
        np.testing.assert_array_equal(naive(w.x,24),w.x[:,-24:])
        np.testing.assert_array_equal(naive(w.x,168),w.x[:,:24])
    def test_split_targets_do_not_cross(self):
        w=make_windows(self.s,stride=7)
        a,b=self.index[24*16],self.index[24*25]
        train,val,test=split_masks(w,a,b)
        self.assertTrue((w.starts[train]+pd.Timedelta(hours=23)<a).all())
        self.assertTrue((w.starts[val]>=a).all())
        self.assertTrue((w.starts[val]+pd.Timedelta(hours=23)<b).all())
        self.assertTrue((w.starts[test]>=b).all())
        self.assertFalse((train & val | train & test | val & test).any())
    def test_missing_hours_not_imputed(self):
        self.s.iloc[200]=np.nan
        w=make_windows(self.s)
        self.assertTrue(np.isfinite(w.x).all())
        self.assertFalse(any(start-pd.Timedelta(hours=168)<=self.index[200]<=start+pd.Timedelta(hours=23) for start in w.starts))
    def test_duplicate_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/"x.csv"
            pd.DataFrame({"timestamp":[self.index[0]]*2,"load_mw":[1.,2.]}).to_csv(path,index=False)
            with self.assertRaises(ValueError): load_hourly(path)
    def test_missing_hour_preserved(self):
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/"x.csv"
            pd.DataFrame({"timestamp":[self.index[0],self.index[2]],"load_mw":[1.,3.]}).to_csv(path,index=False)
            self.assertTrue(np.isnan(load_hourly(path).iloc[1]))

class MetricTests(unittest.TestCase):
    def test_known_values(self):
        m=metrics([1.,3.],[2.,3.])
        self.assertEqual(m["mae_mw"],0.5)
        self.assertAlmostEqual(m["rmse_mw"],2**(-.5))
        self.assertEqual(m["wape_pct"],25.)
    def test_shape_mismatch(self):
        with self.assertRaises(ValueError): metrics([1],[1,2])
    def test_nonfinite(self):
        with self.assertRaises(ValueError): metrics([1],[float("nan")])
    def test_zero_denominator(self):
        self.assertIsNone(metrics([0.],[1.])["wape_pct"])
