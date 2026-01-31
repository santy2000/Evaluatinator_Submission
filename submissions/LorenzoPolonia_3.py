import numpy as np
import torch
import torch.nn as nn

class SineLayer(nn.Module):
    def __init__(self, in_f, out_f, w0=30):
        super().__init__()
        self.linear = nn.Linear(in_f, out_f)
        self.w0 = w0
        nn.init.uniform_(self.linear.weight, -1/in_f, 1/in_f)

    def forward(self, x):
        return torch.sin(self.w0 * self.linear(x))

class Siren(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            SineLayer(2, 64),
            SineLayer(64, 64),
            SineLayer(64, 64),
            nn.Linear(64, 1)
        )

    def forward(self, x):
        return self.net(x)

def predict(train_df, test_df):
    X = torch.tensor(train_df[['x','y']].values, dtype=torch.float32)
    y = torch.tensor(train_df['z'].values, dtype=torch.float32).unsqueeze(1)
    Xt = torch.tensor(test_df[['x','y']].values, dtype=torch.float32)

    model = Siren()
    opt = torch.optim.Adam(model.parameters(), lr=1e-4)

    for _ in range(9000):
        opt.zero_grad()
        loss = torch.abs(model(X) - y).mean()
        loss.backward()
        opt.step()

    return model(Xt).detach().numpy().flatten()
