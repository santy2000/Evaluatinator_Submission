import numpy as np
import torch
import torch.nn as nn

class PiecewiseField(nn.Module):
    def __init__(self, in_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 96),
            nn.ReLU(),
            nn.Linear(96, 96),
            nn.ReLU(),
            nn.Linear(96, 1)
        )

    def forward(self, x):
        return self.net(x)

def predict(train_df, test_df):
    X = torch.tensor(train_df[['x','y']].values, dtype=torch.float32)
    y = torch.tensor(train_df['z'].values, dtype=torch.float32).unsqueeze(1)
    Xt = torch.tensor(test_df[['x','y']].values, dtype=torch.float32)

    Xe = positional_encoding(X, L=5)
    Xte = positional_encoding(Xt, L=5)

    model = PiecewiseField(Xe.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=7e-4)

    for _ in range(7000):
        opt.zero_grad()
        loss = torch.abs(model(Xe) - y).mean()
        loss.backward()
        opt.step()

    return model(Xte).detach().numpy().flatten()
