import numpy as np
import torch
import torch.nn as nn

def positional_encoding(x, L=7):
    enc = [x]
    for i in range(L):
        freq = (2.0 ** i) * np.pi
        enc.append(torch.sin(freq * x))
        enc.append(torch.cos(freq * x))
    return torch.cat(enc, dim=1)

class SmoothField(nn.Module):
    def __init__(self, in_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, 1)
        )

    def forward(self, x):
        return self.net(x)

def predict(train_df, test_df):
    X = torch.tensor(train_df[['x','y']].values, dtype=torch.float32)
    y = torch.tensor(train_df['z'].values, dtype=torch.float32).unsqueeze(1)
    Xt = torch.tensor(test_df[['x','y']].values, dtype=torch.float32)

    Xe = positional_encoding(X, L=7)
    Xte = positional_encoding(Xt, L=7)

    model = SmoothField(Xe.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)

    for _ in range(6000):
        opt.zero_grad()
        loss = ((model(Xe) - y) ** 2).mean()
        loss.backward()
        opt.step()

    return model(Xte).detach().numpy().flatten()
