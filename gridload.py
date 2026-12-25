"""Command line entry point: python -m gridload fetch|benchmark."""
import argparse
from pathlib import Path
import json
import hashlib
import platform
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from gridload_data import fetch, load_hourly
from gridload_windows import make_windows, split_masks, naive
from gridload_metrics import metrics

def benchmark(args):
    s = load_hourly(args.data)
    w = make_windows(s, args.stride)
    val, test = pd.Timestamp(args.val_start, tz="UTC"), pd.Timestamp(args.test_start, tz="UTC")
    train, valid, held = split_masks(w, val, test)
    observed = s.loc[s.index < val].dropna().to_numpy()
    mu, sigma = float(observed.mean()), float(observed.std())
    if sigma <= 0:
        raise ValueError("Training load must vary")
    x, y = (w.x-mu)/sigma, (w.y-mu)/sigma
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    preds = {"Naive 24h": naive(w.x[held], 24), "Naive 168h": naive(w.x[held],168)}
    features = np.column_stack([x,w.calendar])
    ridge = Ridge(alpha=10).fit(features[train], y[train])
    preds["Ridge"] = ridge.predict(features[held])*sigma+mu
    curves = {}
    if args.neural:
        import torch
        from gridload_models import fit, predict
        for kind in ("lstm", "gru"):
            model, curves[kind] = fit(kind, x[train], w.calendar[train], y[train],
                x[valid], w.calendar[valid], y[valid], seed=args.seed, epochs=args.epochs)
            preds[kind.upper()] = predict(model,x[held],w.calendar[held])*sigma+mu
    scores = {name: metrics(w.y[held], p) for name,p in preds.items()}
    pd.DataFrame(scores).T.rename_axis("model").to_csv(out/"metrics.csv")
    horizon_rows = [{"model": key, "horizon_hours": h+1,
                     **metrics(w.y[held][:,h], pred[:,h])}
                     for key,pred in preds.items() for h in range(24)]
    pd.DataFrame(horizon_rows).to_csv(out/"metrics_by_horizon.csv",index=False)
    dates = w.starts[held]
    meta = {"data_sha256":hashlib.sha256(Path(args.data).read_bytes()).hexdigest(),
            "first_hour":str(s.index[0]),"last_hour":str(s.index[-1]),
            "hours":len(s), "missing_or_nonpositive":int(s.isna().sum()),
            "validation_start":str(val), "test_start":str(test),
            "windows":{"train":int(train.sum()),"validation":int(valid.sum()),"test":int(held.sum())},
            "first_test_origin":str(dates[0]),"last_test_origin":str(dates[-1]),
            "seed":args.seed, "epochs_max": args.epochs, "stride_hours":args.stride,
            "python":platform.python_version(), "numpy":np.__version__ ,"pandas":pd.__version__,
            "curves":curves, "torch":torch.__version__ if args.neural else None}
    (out/"run.json").write_text(json.dumps(meta,indent=2),encoding="utf-8")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    n = min(7,len(dates))
    t = [d+pd.Timedelta(hours=h) for d in dates[:n] for h in range(24)]
    fig, ax = plt.subplots(figsize=(12, 4.8),layout="constrained")
    ax.plot(t,w.y[held][:n].ravel()/1000,color="#202a36",label="Actual",linewidth=2)
    for key,p in preds.items():
        ax.plot(t,p[:n].ravel()/1000,label=key,alpha=.8)
    ax.set(title="First seven held-out forecast origins",ylabel="Electric load (GW)",xlabel="UTC")
    ax.legend(ncol=3); ax.grid(alpha=.15)
    fig.autofmt_xdate(); fig.savefig(out/"forecast.png",dpi=140); plt.close(fig)
    fig, ax = plt.subplots(figsize=(9,4.6),layout="constrained")
    for key in preds:
        rows = [r for r in horizon_rows if r["model"]==key]
        ax.plot([r["horizon_hours"] for r in rows],[r["mae_mw"] for r in rows],label=key)
    ax.set(title="Held-out error by forecast horizon",ylabel="MAE (MW)",xlabel="Hours ahead")
    ax.legend(); ax.grid(alpha=.2); fig.savefig(out/"horizon.png",dpi=140); plt.close(fig)
    print(pd.DataFrame(scores).T.round(2).to_string())

def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="command",required=True)
    f=sub.add_parser("fetch"); f.add_argument("--out",default="data/germany.csv",type=Path)
    b=sub.add_parser("benchmark")
    b.add_argument("--data",default="data/germany.csv",type=Path)
    b.add_argument("--out",default="results",type=Path)
    b.add_argument("--val-start",default="2018-01-01")
    b.add_argument("--test-start",default="2019-01-01")
    b.add_argument("--stride",type=int,default=24)
    b.add_argument("--epochs",type=int,default=20)
    b.add_argument("--seed",type=int,default=42)
    b.add_argument("--neural",action="store_true",help="Train LSTM and GRU (requires PyTorch)")
    args=p.parse_args()
    if args.command=="fetch": print(json.dumps(fetch(args.out),indent=2))
    else: benchmark(args)

if __name__=="__main__":
    main()
