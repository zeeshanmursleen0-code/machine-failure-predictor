"""Training loop with early stopping. Logs each epoch to the active MLflow run."""
import copy

import mlflow
import torch
from sklearn.metrics import average_precision_score
from torch import nn

from src import config
from src.dataset import make_loader
from src.model import FailureNet


def predict_proba(model, x):
    model.eval()                      # turns dropout off
    with torch.no_grad():             # no gradients needed for prediction
        return torch.sigmoid(model(torch.tensor(x, dtype=torch.float32))).numpy()


def train_model(params, sets):
    torch.manual_seed(config.SEED)
    x_train, y_train = sets["train"]
    x_val, y_val = sets["val"]

    model = FailureNet(params["hidden1"], params["hidden2"], params["dropout"])
    # Failures are rare, so a missed failure is weighted more heavily.
    pos_weight = torch.tensor(float((y_train == 0).sum() / (y_train == 1).sum()))
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=params["lr"],
                                 weight_decay=params["weight_decay"])
    loader = make_loader(x_train, y_train, params["batch_size"], shuffle=True)
    x_val_t, y_val_t = torch.tensor(x_val), torch.tensor(y_val)

    history = {"train_loss": [], "val_loss": [], "val_pr_auc": []}
    best_loss, best_state, best_epoch = float("inf"), None, 0

    for epoch in range(1, config.MAX_EPOCHS + 1):
        model.train()
        total = 0.0
        for x, y in loader:
            optimizer.zero_grad()           # clear old gradients
            loss = loss_fn(model(x), y)     # forward pass and loss
            loss.backward()                 # compute gradients
            optimizer.step()                # update weights
            total += loss.item() * len(y)

        model.eval()
        with torch.no_grad():
            val_loss = loss_fn(model(x_val_t), y_val_t).item()
        values = {"train_loss": total / len(y_train), "val_loss": val_loss,
                  "val_pr_auc": average_precision_score(y_val, predict_proba(model, x_val))}
        for key, value in values.items():
            history[key].append(float(value))
        mlflow.log_metrics(values, step=epoch)

        if val_loss < best_loss:
            best_loss, best_epoch = val_loss, epoch
            best_state = copy.deepcopy(model.state_dict())
        elif epoch - best_epoch >= config.PATIENCE:
            break                           # early stopping

    model.load_state_dict(best_state)
    history["best_epoch"] = best_epoch
    return model, history
