import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from torch.utils.data import DataLoader, TensorDataset

def predict(train_df, test_df):
    torch.manual_seed(123)

    coords = train_df[['x', 'y', 'z']].astype(float)
    points = torch.tensor(coords.values, dtype=torch.float32)
    points = points.to("cuda")
    perm = torch.randperm(points.shape[0])
    points = points[perm]

    n_train = 2000
    n_val = points.shape[0] - n_train

    x_train = points[:n_train, :2]
    x_val = points[n_train:, :2]

    mean = x_train.mean(dim=0, keepdim=True)
    std  = x_train.std(dim=0, keepdim=True) + 1e-6
    x_train = (x_train - mean) / std
    x_val   = (x_val   - mean) / std

    y_train = points[:n_train, 2].view(-1, 1)
    y_val = points[n_train:, 2].view(-1, 1)

    m = 33
    scales = [1.0, 5.0, 20.0]
    
    class FourierLayer(nn.Module):
        def __init__(self, in_dim, m, scales):
            super().__init__()

            m_per = m // len(scales)

            Bs = []
            for s in scales:
                B = torch.randn(m_per, in_dim) * s
                Bs.append(B)

            B = torch.cat(Bs, dim=0)

            self.B = nn.Parameter(B)

        def forward(self, x):
            XB = x @ self.B.T
            return torch.cat([torch.sin(XB), torch.cos(XB)], dim=1)

    class MLP(nn.Module):
        def __init__(self, in_dim, m, scales):
            super().__init__()

            self.fourier = FourierLayer(in_dim, m, scales)

            self.net = nn.Sequential(
                nn.Linear(2 * m, 256),
                nn.Tanh(),
                nn.Linear(256, 256),
                nn.Tanh(),
                nn.Linear(256, 1)
            )

        def forward(self, x):
            x = self.fourier(x)
            return self.net(x)


    model = MLP(in_dim=2, m=m, scales=scales).cuda()
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(
        [
            {"params": model.fourier.parameters(), "lr": 1e-4},
            {"params": model.net.parameters(), "lr": 1e-3},
        ],
        weight_decay=1e-4
    )
    batch_size = 256
    train_dataset = TensorDataset(x_train, y_train)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

    epochs = 1000

    train_losses = []
    val_losses = []

    patience = 50 
    min_delta = 1e-6 
    best_val_loss = float("inf")
    best_state = None
    epochs_no_improve = 0
    for epoch in range(epochs):
        model.train()
        epoch_loss = 0.0
        
        for x_batch, y_batch in train_loader:
            optimizer.zero_grad()
            y_pred = model(x_batch)
            loss = criterion(y_pred, y_batch)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
        
        epoch_loss /= len(train_loader)
        train_losses.append(epoch_loss)

        model.eval()
        with torch.no_grad():
            val_loss = criterion(model(x_val), y_val).item()
        val_losses.append(val_loss)

        if val_loss < best_val_loss - min_delta:
            best_val_loss = val_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1

        if epoch % 50 == 0:
            print(
                f"Epoch {epoch:4d} | "
                f"Train = {epoch_loss:.3e} | "
                f"Val = {val_loss:.3e}"
            )

        if epochs_no_improve >= patience:
            print(f"\nEarly stopping at epoch {epoch}")
            break
            
    model.load_state_dict(best_state)

    test_coords = test_df[['x', 'y', 'z']].astype(float)
    test_points = torch.tensor(test_coords.values, dtype=torch.float32).to("cuda")

    x_test = test_points[:, :2]
    x_test = (x_test - mean) / std

    model.eval()
    with torch.no_grad():
        y_pred_test = model(x_test)
    
    return np.array(y_pred_test.cpu()).flatten()
