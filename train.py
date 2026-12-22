#person 2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import optuna
import pandas as pd
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

EPOCHS = 8
TRIALS = 6

basic = [T.Resize((64, 64)), T.ToTensor(), T.Normalize([0.5], [0.5])]
augment = [T.RandomHorizontalFlip(), T.RandomRotation(10),
           T.ColorJitter(brightness=0.4, contrast=0.4)]


class EyeDataset(Dataset):
    def __init__(self, split):
        df = pd.read_csv("data/splits.csv")
        self.df = df[df.split == split]
        self.transform = T.Compose(augment + basic if split == "train" else basic)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        row = self.df.iloc[i]
        image = Image.open(row.path).convert("L")  # L = grayscale
        return self.transform(image), int(row.label)


def make_model(dropout):
    # shapes: 1x64x64 -> 16x32x32 -> 32x16x16 -> 64x8x8 -> 2 outputs
    return nn.Sequential(
        nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Flatten(), nn.Dropout(dropout), nn.Linear(64 * 8 * 8, 2))


loss_fn = nn.CrossEntropyLoss()


def train_one_epoch(model, loader, optimizer):
    model.train()
    total = 0
    for x, y in loader:
        optimizer.zero_grad()      # clear old gradients
        out = model(x)             # forward
        loss = loss_fn(out, y)     # loss
        loss.backward()            # backward
        optimizer.step()           # update weights
        total += loss.item() * len(y)
    return total / len(loader.dataset)


def validate(model, loader):
    model.eval()
    total, correct = 0, 0
    with torch.no_grad():
        for x, y in loader:
            out = model(x)
            total += loss_fn(out, y).item() * len(y)
            correct += (out.argmax(1) == y).sum().item()
    return total / len(loader.dataset), correct / len(loader.dataset)


def objective(trial):
    lr = trial.suggest_float("lr", 0.0001, 0.01, log=True)
    batch_size = trial.suggest_categorical("batch_size", [32, 64])
    dropout = trial.suggest_float("dropout", 0.2, 0.5)

    train_loader = DataLoader(EyeDataset("train"), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(EyeDataset("val"), batch_size=batch_size)
    model = make_model(dropout)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    with mlflow.start_run(run_name=f"trial_{trial.number}"):
        mlflow.log_params(trial.params)
        train_losses, val_losses = [], []
        for epoch in range(EPOCHS):
            train_loss = train_one_epoch(model, train_loader, optimizer)
            val_loss, val_acc = validate(model, val_loader)
            train_losses.append(train_loss)
            val_losses.append(val_loss)
            mlflow.log_metrics({"train_loss": train_loss, "val_loss": val_loss,
                                "val_acc": val_acc}, step=epoch)
            print(f"trial {trial.number} epoch {epoch}: val_acc {val_acc:.3f}")

        fig = plt.figure()
        plt.plot(train_losses, label="train")
        plt.plot(val_losses, label="validation")
        plt.xlabel("epoch")
        plt.ylabel("loss")
        plt.legend()
        mlflow.log_figure(fig, "loss_curve.png")
        plt.close(fig)

        info = mlflow.pytorch.log_model(model, name="model", serialization_format="pickle")
        trial.set_user_attr("model_uri", info.model_uri)
    return val_loss


if __name__ == "__main__":
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("NeendAlert")
    study = optuna.create_study()  # keeps the lowest validation loss
    study.optimize(objective, n_trials=TRIALS)
    with open("best_model.txt", "w") as f:
        f.write(study.best_trial.user_attrs["model_uri"])
    print("Best settings:", study.best_params)
