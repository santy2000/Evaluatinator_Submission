def predict(train_df, test_df):
    import torch
    import torch.nn as nn
    import torch.optim as optim
    import numpy as np

    # -------------------------
    # Prepare data
    # -------------------------
    target = 'z'

    X_train = train_df.drop(columns=[target], errors='ignore').values
    y_train = train_df[target].values

    X_test = test_df.drop(columns=[target], errors='ignore').values

    X_train = torch.tensor(X_train, dtype=torch.float32)
    X_test = torch.tensor(X_test, dtype=torch.float32)

    # Detect task type
    unique_vals = np.unique(y_train)
    is_classification = len(unique_vals) <= 10 and set(unique_vals).issubset({0, 1})

    if is_classification:
        y_train = torch.tensor(y_train, dtype=torch.long)
        output_dim = len(unique_vals)
        loss_fn = nn.CrossEntropyLoss()
    else:
        y_train = torch.tensor(y_train, dtype=torch.float32).view(-1, 1)
        output_dim = 1
        loss_fn = nn.MSELoss()

    input_dim = X_train.shape[1]

    # -------------------------
    # Neural Network
    # -------------------------
    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = nn.Sequential(
                nn.Linear(input_dim, 64),
                nn.ReLU(),
                nn.Linear(64, 64),
                nn.ReLU(),
                nn.Linear(64, output_dim)
            )

        def forward(self, x):
            return self.model(x)

    net = Net()
    optimizer = optim.Adam(net.parameters(), lr=0.01)

    # -------------------------
    # Training
    # -------------------------
    epochs = 200
    for _ in range(epochs):
        optimizer.zero_grad()
        outputs = net(X_train)

        if is_classification:
            loss = loss_fn(outputs, y_train)
        else:
            loss = loss_fn(outputs, y_train)

        loss.backward()
        optimizer.step()

    # -------------------------
    # Prediction
    # -------------------------
    net.eval()
    with torch.no_grad():
        outputs = net(X_test)

        if is_classification:
            predictions = torch.argmax(outputs, dim=1).numpy()
        else:
            predictions = outputs.numpy().flatten()

    return predictions
