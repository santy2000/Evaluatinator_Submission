import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.optim as optim

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error


def predict(train_df, test_df):
    """
    Train a model and return predictions.

    Args:
        train_df: pandas DataFrame with training data (includes 'z' column)
        test_df: pandas DataFrame with test features (no 'z' column)

    Returns:
        Predictions as numpy array
    """

    # =========================
    # 1. Reproduzierbarkeit
    # =========================
    torch.manual_seed(42)
    np.random.seed(42)


    # =========================
    # 2. Daten laden
    # =========================
    data = train_df.copy()

    X = data[["x", "y"]].values.astype(np.float32)
    y = data["z"].values.astype(np.float32).reshape(-1, 1)


    # =========================
    # 3. Train / Val / Test Split
    # =========================
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.3, random_state=42
    )

    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, random_state=42
    )


    # =========================
    # 4. Skalierung
    # =========================
    scaler_X = StandardScaler()
    scaler_y = StandardScaler()

    X_train = scaler_X.fit_transform(X_train)
    X_val   = scaler_X.transform(X_val)
    X_test  = scaler_X.transform(X_test)

    y_train = scaler_y.fit_transform(y_train)
    y_val   = scaler_y.transform(y_val)
    y_test  = scaler_y.transform(y_test)


    # =========================
    # 5. Tensoren
    # =========================
    X_train = torch.tensor(X_train)
    y_train = torch.tensor(y_train)

    X_val = torch.tensor(X_val)
    y_val = torch.tensor(y_val)

    X_test = torch.tensor(X_test)
    y_test = torch.tensor(y_test)


    # =========================
    # 6. Modell
    # =========================
    class MLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(2, 256),
                nn.Tanh(),  # oder nn.SiLU() / nn.GELU()
                nn.Linear(256, 256),
                nn.Tanh(),
                nn.Linear(256, 128),
                nn.Tanh(),
                nn.Linear(128, 64),
                nn.Tanh(),
                nn.Linear(64, 1)
            )

        def forward(self, x):
            return self.net(x)


    model = MLP()


    # =========================
    # 7. Loss & Optimizer
    # =========================
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-4)


    # =========================
    # 8. Training
    # =========================
    epochs = 1500
    batch_size = 64
    patience = 300

    best_val_loss = np.inf
    patience_counter = 0

    for epoch in range(epochs):
        model.train()
        permutation = torch.randperm(X_train.size(0))

        for i in range(0, X_train.size(0), batch_size):
            idx = permutation[i:i + batch_size]
            batch_X = X_train[idx]
            batch_y = y_train[idx]

            optimizer.zero_grad()
            loss = criterion(model(batch_X), batch_y)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_loss = criterion(model(X_val), y_val).item()

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            best_model_state = model.state_dict()
        else:
            patience_counter += 1

        if patience_counter >= patience:
            break


    model.load_state_dict(best_model_state)


    # =========================
    # 9. Optional: Test-MSE
    # =========================
    model.eval()
    with torch.no_grad():
        y_pred_scaled = model(X_test).numpy()

    y_pred = scaler_y.inverse_transform(y_pred_scaled)
    y_test_orig = scaler_y.inverse_transform(y_test.numpy())

    mse = mean_squared_error(y_test_orig, y_pred)
    print(f"Test MSE: {mse:.6f}")


    # =========================
    # 10. Vorhersage für test_df
    # =========================
    X_test_points = test_df[["x", "y"]].values.astype(np.float32)
    X_test_points_scaled = scaler_X.transform(X_test_points)
    X_test_points_tensor = torch.tensor(X_test_points_scaled)

    model.eval()
    with torch.no_grad():
        z_pred_scaled = model(X_test_points_tensor).numpy()

    z_pred = scaler_y.inverse_transform(z_pred_scaled)

    return z_pred.flatten()
