import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

def predict(train_df, test_df):

    # -----------------------------
    # Konfiguration
    # -----------------------------

    EPOCHS = 2000
    BATCH_SIZE = 256
    LEARNING_RATE = 1e-3
    WEIGHT_DECAY = 1e-6
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # -----------------------------
    # Netzwerkdefinition
    # -----------------------------
    class Approximator(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(2, 128),
                nn.LeakyReLU(0.01),
                nn.Linear(128, 128),
                nn.LeakyReLU(0.01),
                nn.Linear(128, 128),
                nn.LeakyReLU(0.01),
                nn.Linear(128, 1)
            )

        def forward(self, x):
            return self.net(x)

    # -----------------------------
    # Daten laden
    # -----------------------------
   
    X_train = train_df[["x", "y"]].values.astype(np.float32)
    y_train = train_df["z"].values.astype(np.float32).reshape(-1, 1)

    # Normalisierung
    X_mean = X_train.mean(axis=0)
    X_std = X_train.std(axis=0) + 1e-8
    y_mean = y_train.mean()
    y_std = y_train.std() + 1e-8

    X_train = (X_train - X_mean) / X_std
    y_train = (y_train - y_mean) / y_std

    X_train = torch.tensor(X_train)
    y_train = torch.tensor(y_train)

    dataset = TensorDataset(X_train, y_train)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

    # -----------------------------
    # Modell, Loss, Optimierer
    # -----------------------------
    model = Approximator().to(DEVICE)
    criterion = nn.SmoothL1Loss()  # Huber Loss
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

    # -----------------------------
    # Training
    # -----------------------------
    
    model.train()
    for epoch in range(EPOCHS):
        total_loss = 0.0
        for xb, yb in loader:
            xb = xb.to(DEVICE)
            yb = yb.to(DEVICE)

            optimizer.zero_grad()
            pred = model(xb)
            loss = criterion(pred, yb)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        if (epoch + 1) % 500 == 0:
            print(f"Epoch {epoch+1:4d} | Loss: {total_loss / len(loader):.6f}")

    # -----------------------------
    # Testpunkte vorhersagen
    # -----------------------------
    
    X_test = test_df[["x", "y"]].values.astype(np.float32)
    X_test = (X_test - X_mean) / X_std
    X_test = torch.tensor(X_test).to(DEVICE)

    model.eval()
    with torch.no_grad():
        z_pred = model(X_test).cpu().numpy()

    z_pred = z_pred * y_std + y_mean
    z_pred.flatten()
    
    return z_pred
