import numpy as np
import pandas as pd

def predict(train_df: pd.DataFrame, test_df: pd.DataFrame) -> np.ndarray:
    """
    Train a PyTorch Neural Network with Gaussian Activations
    on train_df and return predictions for test_df.
    """
    # --- Imports ---
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import DataLoader, TensorDataset

    # --- 1. Reproducibility & Device Setup ---
    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # --- 2. Data Preparation ---
    feature_cols = [c for c in train_df.columns if c != 'z']
    
    # Training Data
    X_train = train_df[feature_cols].values.astype(np.float32)
    # Use double brackets [['z']] to keep it 2D (N, 1) automatically
    y_train = train_df[['z']].values.astype(np.float32)

    # Test Data
    X_test = test_df[feature_cols].values.astype(np.float32)

    # Loader
    train_dataset = TensorDataset(torch.tensor(X_train), torch.tensor(y_train))
    train_loader = DataLoader(train_dataset, batch_size=256, shuffle=True)

    # --- 3. Model Architecture (Gaussian MLP) ---
    
    class GaussianActivation(nn.Module):
        """
        Applies g(x) = exp(-x^2)
        """
        def forward(self, x):
            return torch.exp(-x**2)

    class GaussianNetwork(nn.Module):
        def __init__(self, input_dim, hidden_dim=256):
            super().__init__()
            
            # Standard MLP but with Gaussian activations
            self.net = nn.Sequential(
                nn.Linear(input_dim, hidden_dim),
                GaussianActivation(),
                nn.Linear(hidden_dim, hidden_dim),
                GaussianActivation(),
                nn.Linear(hidden_dim, hidden_dim),
                GaussianActivation(),
                nn.Linear(hidden_dim, 1)
            )

        def forward(self, x):
            return self.net(x)

    # --- 4. Initialization ---
    input_dim = len(feature_cols)
    model = GaussianNetwork(input_dim=input_dim, hidden_dim=256).to(device)
    
    criterion = nn.MSELoss()
    optimizer = optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-5)
    
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=30
    )
    # --- 5. Training Loop ---
    epochs = 1000
    model.train()
    
    for epoch in range(epochs):
        epoch_loss = 0
        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            
            optimizer.zero_grad()
            preds = model(batch_x)
            loss = criterion(preds, batch_y)
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
        
        # Step scheduler
        avg_loss = epoch_loss / len(train_loader)
        scheduler.step(avg_loss)

    # --- 6. Inference ---
    model.eval()
    with torch.no_grad():
        X_test_tensor = torch.tensor(X_test).to(device)
        predictions = model(X_test_tensor)
        
    return predictions.cpu().numpy().flatten()

# func2 datasets accurycy - MSE:0.006
#func1 datasets accuracy - MSE:0.0001