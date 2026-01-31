import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np

# GPU oder CPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# =====================
# Konfiguration
# =====================
FEATURE_TYPE = 'polynomial'
HIDDEN_LAYERS = [128, 128]
ACTIVATION = nn.Tanh
OPT = 'LBFGS'


# =====================
# Feature Engineering
# =====================
def polynomial_lift(x):
    """Lifting: x, y, x^2, y^2, x*y"""
    x1 = x[:, 0:1]
    x2 = x[:, 1:2]
    return torch.cat([x1, x2, x1**2, x2**2, x1 * x2], dim=1)


# =====================
# Neural Network
# =====================
class ApproxNet(nn.Module):
    def __init__(self, feature_type, hidden_sizes, output_dim=1):
        super().__init__()
        self.feature_type = feature_type

        if feature_type == 'polynomial':
            input_dim = 5
        elif feature_type == 'circle':
            input_dim = 3
        elif feature_type == 'fourier':
            input_dim = 128
        else:
            input_dim = 2

        layers = []
        last_dim = input_dim
        for h in hidden_sizes:
            layers.append(nn.Linear(last_dim, h))
            layers.append(ACTIVATION())
            last_dim = h

        layers.append(nn.Linear(last_dim, output_dim))
        self.mlp = nn.Sequential(*layers)

    def forward(self, x):
        if self.feature_type == 'polynomial':
            x = polynomial_lift(x)
        return self.mlp(x)


# =====================
# Evaluatinator Entry Point
# =====================
def predict(train_df, test_df):
    """
    train_df: DataFrame mit Spalten ['x', 'y', 'z']
    test_df:  DataFrame mit Spalten ['x', 'y']
    Rückgabe: 1D array der z-Vorhersagen
    """

    # --- Tensors ---
    X_train = torch.tensor(train_df[['x', 'y']].values, dtype=torch.float32).to(device)
    y_train = torch.tensor(train_df[['z']].values, dtype=torch.float32).to(device)
    X_test = torch.tensor(test_df[['x', 'y']].values, dtype=torch.float32).to(device)

    # --- Modell ---
    model = ApproxNet(FEATURE_TYPE, HIDDEN_LAYERS).to(device)
    criterion = nn.MSELoss()

    # --- Optimizer ---
    if OPT == 'LBFGS':
        optimizer = optim.LBFGS(
            model.parameters(),
            lr=1.0,
            max_iter=100,
            history_size=100,
            tolerance_grad=1e-10,
            tolerance_change=1e-10,
            line_search_fn="strong_wolfe"
        )

        def closure():
            optimizer.zero_grad()
            loss = criterion(model(X_train), y_train)
            loss.backward()
            return loss

        for _ in range(50):
            optimizer.step(closure)

    else:  # Adam fallback
        optimizer = optim.Adam(model.parameters(), lr=1e-3)
        for _ in range(2000):
            optimizer.zero_grad()
            loss = criterion(model(X_train), y_train)
            loss.backward()
            optimizer.step()

    # --- Vorhersage ---
    model.eval()
    with torch.no_grad():
        z_pred = model(X_test).cpu().numpy().flatten()

    return z_pred