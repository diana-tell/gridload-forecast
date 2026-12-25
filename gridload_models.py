"""Neural models with direct 24-hour output and a weekly baseline skip."""
import copy
import numpy as np
import torch
from torch import nn
from torch.utils.data import TensorDataset, DataLoader

class RecurrentForecast(nn.Module):
    def __init__(self, kind: str, calendar_dim: int = 11):
        super().__init__()
        rnn = {"lstm": nn.LSTM, "gru": nn.GRU}[kind]
        self.encoder = rnn(1, 32, num_layers=2, dropout=0.1, batch_first=True)
        self.head = nn.Sequential(nn.Linear(32+48+calendar_dim, 64), nn.ReLU(),
                                  nn.Linear(64, 24))
    def forward(self, history, calendar):
        z, _ = self.encoder(history.unsqueeze(-1))
        # Residual over weekly profile, with access to yesterday's pattern.
        seasonal = history[:, :24]
        inputs = torch.cat([z[:, -1], history[:, -24:], seasonal, calendar], dim=1)
        return seasonal + self.head(inputs)

def fit(kind, x, c, y, xv, cv, yv, seed=42, epochs=20):
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    rng = torch.Generator().manual_seed(seed)
    model = RecurrentForecast(kind)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)
    loss = nn.L1Loss()
    tensor = lambda z: torch.from_numpy(np.asarray(z, dtype=np.float32))
    dataset = TensorDataset(tensor(x), tensor(c), tensor(y))
    loader = DataLoader(dataset, batch_size=64, shuffle=True, generator=rng)
    best, state, wait, history = float("inf"), None, 0, []
    xv, cv, yv = tensor(xv), tensor(cv), tensor(yv)
    for epoch in range(epochs):
        model.train()
        for bx, bc, by in loader:
            optimizer.zero_grad()
            loss(model(bx,bc),by).backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        model.eval()
        with torch.no_grad():
            val = float(loss(model(xv, cv), yv))
        history.append({"epoch": epoch+1, "validation_mae_standardized": val})
        if val < best - 1e-5:
            best, state, wait = val, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
        if wait >= 5:
            break
    if state is None:
        raise RuntimeError("Training produced no finite validation loss")
    model.load_state_dict(state)
    model.eval()
    return model, history

def predict(model, x, calendar):
    with torch.no_grad():
        return model(torch.tensor(x, dtype=torch.float32),
                     torch.tensor(calendar, dtype=torch.float32)).numpy()
