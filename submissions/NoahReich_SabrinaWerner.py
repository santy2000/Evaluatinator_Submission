import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import numpy as np


def predict(train_df: pd.DataFrame, test_df):
    """
    Train a model and return predictions.
    
    Args:
        train_df: pandas DataFrame with training data (includes 'z' column)
        test_df: pandas DataFrame with test features (no 'z' column)
    
    Returns:
        Predictions as numpy array, pandas Series, or list
    """
    
    validation_df = train_df.sample(len(train_df.index) // 10)
    train_df.drop(validation_df.index)

    model, history = train_model(train_df, number_of_epochs=1000, batch_size=len(train_df.index) // 10, validation_data=validation_df)

    #history = history["validation loss"].values
    #best_index = 0
    #best = history[best_index]
    #for i in range(best_index + 1, len(history)):
    #    if history[i] >= best:
    #        continue
    #    best_index = i
    #    best = history[i]
    #print(f"    ! Best loss was after {best_index} iterations. ({best})")
    #print(f"Best loss was after {best_index} iterations. ({best})")
    #print("ABC")

    model.eval()
    test_tensor_xy = torch.from_numpy(test_df[["x", "y"]].values.astype(np.float32))
    predictions : torch.tensor = model(test_tensor_xy).squeeze(1)


    return predictions.detach().numpy()

def train_model(training_data: pd.DataFrame, number_of_epochs=100, batch_size=64, validation_data=None) -> tuple:
    #print(f"Training model for {number_of_epochs} epochs, with a batch size of {batch_size}...")

    model = OurModel()
    criterion = nn.MSELoss()
    optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-5) # lr -3, wd -4
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=300)

    dataset = OurDataset(training_data)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    validation_dataset : OurDataset
    history: list = []
    validation_history: list = []
    if not validation_data is None:
        validation_dataset = OurDataset(validation_data)

    #last_history = []
    for epoch in range(number_of_epochs):
        for batch_index, (xy, z) in enumerate(dataloader):
            model.train()
            optimizer.zero_grad()
            outputs = model(xy).squeeze(1)
            loss = criterion(outputs, z)
            loss.backward()
            optimizer.step()
            scheduler.step()
        if (epoch + 1) % 100 == 0:
            print(f"    ✓ {epoch + 1} / {number_of_epochs} epochs done")
            #print(f"Epoch {epoch + 1} / {number_of_epochs} done")

        model.eval()
        predictions = model(dataset.xy).squeeze(1)
        loss = criterion(predictions, dataset.z)
        history.append(loss.item())

        if validation_data is None:
            continue

        validation_prediction = model(validation_dataset.xy).squeeze(1)
        val_loss = criterion(validation_dataset.z, validation_prediction)
        validation_history.append(val_loss.item())
        #if (epoch + 1) % 100 == 0:
        #    print(f"Epoch {epoch + 1} / {number_of_epochs} loss={loss.item()}; validation loss={val_loss.item()}")
    #print(f"Training complete!")
    history_data = pd.DataFrame(columns=["training loss", "validation loss"])
    history_data.index.name = "epoch"
    
    for i in range(len(history)):
        if validation_data is None:
            history_data.loc[i] = (history[i], 0)
        else:
            history_data.loc[i] = (history[i], validation_history[i])

    return (model, history_data)

class OurModel(nn.Module):
    def __init__(self, in_dim=2, width=64, depth=6, out_dim=1):
        super().__init__()
        layers = []
        layers += [nn.Linear(in_dim, width), nn.Tanh()]
        for _ in range(depth-1):
            layers += [nn.Linear(width, width), nn.Tanh()]
        layers += [nn.Linear(width, out_dim)]
        self.net = nn.Sequential(*layers)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m):
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight, gain=nn.init.calculate_gain('tanh'))
            nn.init.zeros_(m.bias)

    def forward(self, x):
        return self.net(x)

class OurDataset(Dataset):
    def __init__(self, data):
        super().__init__()
        self.xy = torch.from_numpy(data[["x", "y"]].values.astype(np.float32))
        self.z = torch.from_numpy(data["z"].values.astype(np.float32))
    def __len__(self):
        return len(self.xy)
    def __getitem__(self, index):
        return (self.xy[index], self.z[index])