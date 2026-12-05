
import json

import torch
import torch.nn as nn
import torch.optim as optim

from config.config import (
    DEVICE,
    RANDOM_SEED,
    ARTIFACTS_DIR,
    STOCK_NUM_EPOCHS,
    STOCK_LEARNING_RATE,
    STOCK_EARLY_STOPPING_PATIENCE,
    STOCK_MODEL_FILENAME
)

from stock_prediction.model import BiLSTMForecaster
from stock_prediction.dataset import build_dataloaders
from stock_prediction.preprocessing import download_prices


def initialize_training():

    torch.manual_seed(RANDOM_SEED)

    model = BiLSTMForecaster().to(DEVICE)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=STOCK_LEARNING_RATE)

    return model, criterion, optimizer


def run_epoch(model, loader, criterion, optimizer=None):
    """Une époque ; entraîne si un optimiseur est fourni, sinon évalue."""

    training = optimizer is not None
    model.train(training)

    running_loss, total = 0.0, 0

    with torch.set_grad_enabled(training):

        for inputs, targets in loader:

            inputs = inputs.to(DEVICE)
            targets = targets.to(DEVICE)

            if training:
                optimizer.zero_grad()

            outputs = model(inputs)
            loss = criterion(outputs, targets)

            if training:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

            running_loss += loss.item() * inputs.size(0)
            total += inputs.size(0)

    return running_loss / total


def train_model(
    model,
    train_loader,
    valid_loader,
    criterion,
    optimizer,
    num_epochs=STOCK_NUM_EPOCHS,
    patience=STOCK_EARLY_STOPPING_PATIENCE,
    model_filename=STOCK_MODEL_FILENAME
):

    history = {"train_loss": [], "valid_loss": []}

    best_valid_loss = float("inf")
    best_state = None
    epochs_without_improvement = 0

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    best_model_path = ARTIFACTS_DIR / model_filename

    for epoch in range(num_epochs):

        train_loss = run_epoch(model, train_loader, criterion, optimizer)
        valid_loss = run_epoch(model, valid_loader, criterion)

        history["train_loss"].append(train_loss)
        history["valid_loss"].append(valid_loss)

        print(f"\nÉpoque [{epoch + 1}/{num_epochs}]")
        print(f"Train Loss : {train_loss:.6f}")
        print(f"Valid Loss : {valid_loss:.6f}")

        if valid_loss < best_valid_loss:

            best_valid_loss = valid_loss
            epochs_without_improvement = 0

            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }

            torch.save(best_state, best_model_path)
            print("Meilleur modèle sauvegardé.")

        else:
            epochs_without_improvement += 1

            if epochs_without_improvement >= patience:
                print("Arrêt anticipé.")
                break

    model.load_state_dict(best_state)

    print("\nEntraînement terminé.")
    print(f"Meilleure perte de validation : {best_valid_loss:.6f}")
    print(f"Modèle sauvegardé : {best_model_path}")

    return model, history


if __name__ == "__main__":

    from stock_prediction.evaluate import evaluate_model

    prices = download_prices()
    close = prices["Close"].values

    print(f"{len(close)} cours, du {prices.index[0].date()} "
          f"au {prices.index[-1].date()}")

    loaders, split = build_dataloaders(close)

    model, criterion, optimizer = initialize_training()

    model, history = train_model(
        model, loaders["train"], loaders["valid"], criterion, optimizer
    )

    results = evaluate_model(model, split, close)

    meta = {
        "date_start": str(prices.index[0].date()),
        "date_end": str(prices.index[-1].date()),
        "n_observations": int(len(close)),
        "history": history,
        "test_metrics_bilstm": results["bilstm"],
        "test_metrics_naive": results["naive"]
    }

    with open(ARTIFACTS_DIR / "stock_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1)

    print("\nBi-LSTM :", results["bilstm"])
    print("Naïf    :", results["naive"])
