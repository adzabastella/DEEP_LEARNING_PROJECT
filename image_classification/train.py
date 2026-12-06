
import copy
import json
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score
)

from config.config import (
    DEVICE,
    RANDOM_SEED,
    ARTIFACTS_DIR,
    RAW_DATA_DIR,
    BATCH_SIZE,
    NUM_WORKERS,
    NUM_CLASSES
)

from image_classification.model import FruitMobileNetV3Small
from image_classification.dataset import FruitDataset
from image_classification.preprocessing import get_transforms


# 1. CONFIGURATION


MODEL_FILENAME = "best_fruit_mobilenet_v3_small.pth"

NUM_EPOCHS = 12
LEARNING_RATE = 0.001
WEIGHT_DECAY = 1e-4
PATIENCE = 4

BATCH_SIZE_TRAIN = BATCH_SIZE

ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)


# 2. REPRODUCTIBILITÉ

def set_seed(seed=RANDOM_SEED):

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# 3. CHARGEMENT DES DONNÉES


def create_dataloaders():

    train_dataset = FruitDataset(
    partition="train",
    transform=get_transforms("train")
    )

    valid_dataset = FruitDataset(
    partition="valid",
    transform=get_transforms("valid")
    )


    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE_TRAIN,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available()
    )

    valid_loader = DataLoader(
        valid_dataset,
        batch_size=BATCH_SIZE_TRAIN,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available()
    )

    print("\nChargement des données terminé.")
    print(f"Images train : {len(train_dataset)}")
    print(f"Images valid : {len(valid_dataset)}")

    return train_loader, valid_loader



# 4. INITIALISATION DU MODÈLE

def initialize_model():

    model = FruitMobileNetV3Small(
        num_classes=NUM_CLASSES,
        pretrained=True
    )

    # Première phase : entraînement du classifieur uniquement
    model.freeze_backbone()

    model = model.to(DEVICE)

    trainable_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    total_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    print("\nArchitecture : MobileNetV3-Small")
    print(f"Device : {DEVICE}")
    print(f"Paramètres totaux : {total_parameters:,}")
    print(f"Paramètres entraînables : {trainable_parameters:,}")

    return model


# 5. ENTRAÎNEMENT D'UNE ÉPOQUE

def train_one_epoch(
    model,
    train_loader,
    criterion,
    optimizer
):

    model.train()

    # Les couches gelées restent en mode évaluation.
    # Cela évite de modifier leurs statistiques BatchNorm.
    if isinstance(model, FruitMobileNetV3Small):
        model.backbone.features.eval()

    running_loss = 0.0
    all_predictions = []
    all_labels = []

    for images, labels in train_loader:

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad(set_to_none=True)

        outputs = model(images)

        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)

        predictions = torch.argmax(outputs, dim=1)

        all_predictions.extend(
            predictions.detach().cpu().numpy()
        )

        all_labels.extend(
            labels.detach().cpu().numpy()
        )

    epoch_loss = running_loss / len(train_loader.dataset)

    epoch_accuracy = accuracy_score(
        all_labels,
        all_predictions
    )

    epoch_f1 = f1_score(
        all_labels,
        all_predictions,
        average="macro",
        zero_division=0
    )

    return epoch_loss, epoch_accuracy, epoch_f1


# 6. ÉVALUATION SUR VALIDATION

def evaluate_one_epoch(
    model,
    valid_loader,
    criterion
):

    model.eval()

    running_loss = 0.0

    all_predictions = []
    all_labels = []

    with torch.no_grad():

        for images, labels in valid_loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)

            loss = criterion(outputs, labels)

            running_loss += loss.item() * images.size(0)

            predictions = torch.argmax(outputs, dim=1)

            all_predictions.extend(
                predictions.cpu().numpy()
            )

            all_labels.extend(
                labels.cpu().numpy()
            )

    epoch_loss = running_loss / len(valid_loader.dataset)

    metrics = {
        "accuracy": accuracy_score(
            all_labels,
            all_predictions
        ),

        "precision_macro": precision_score(
            all_labels,
            all_predictions,
            average="macro",
            zero_division=0
        ),

        "recall_macro": recall_score(
            all_labels,
            all_predictions,
            average="macro",
            zero_division=0
        ),

        "f1_macro": f1_score(
            all_labels,
            all_predictions,
            average="macro",
            zero_division=0
        )
    }

    return epoch_loss, metrics



# 7. SAUVEGARDE DU MEILLEUR MODÈLE

def save_checkpoint(
    model,
    optimizer,
    epoch,
    best_valid_loss,
    history
):

    checkpoint = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "epoch": epoch,
        "best_valid_loss": best_valid_loss,
        "num_classes": NUM_CLASSES,
        "architecture": "mobilenet_v3_small",
        "history": history
    }

    checkpoint_path = ARTIFACTS_DIR / MODEL_FILENAME

    torch.save(checkpoint, checkpoint_path)

    return checkpoint_path


# 8. ENTRAÎNEMENT COMPLET

def train_model(
    num_epochs=NUM_EPOCHS,
    patience=PATIENCE
):

    set_seed()

    train_loader, valid_loader = create_dataloaders()

    model = initialize_model()

    criterion = nn.CrossEntropyLoss()

    optimizer = optim.AdamW(
        filter(
            lambda parameter: parameter.requires_grad,
            model.parameters()
        ),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

    scheduler = ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=2
    )

    history = {
        "train_loss": [],
        "train_accuracy": [],
        "train_f1_macro": [],
        "valid_loss": [],
        "valid_accuracy": [],
        "valid_precision_macro": [],
        "valid_recall_macro": [],
        "valid_f1_macro": []
    }

    best_valid_loss = float("inf")
    best_model_state = copy.deepcopy(model.state_dict())

    epochs_without_improvement = 0

    start_time = time.time()

    print("\nDébut de l'entraînement MobileNetV3-Small")
    print("=" * 60)

    for epoch in range(num_epochs):

        train_loss, train_accuracy, train_f1 = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer
        )

        valid_loss, valid_metrics = evaluate_one_epoch(
            model,
            valid_loader,
            criterion
        )

        scheduler.step(valid_loss)

        history["train_loss"].append(train_loss)
        history["train_accuracy"].append(train_accuracy)
        history["train_f1_macro"].append(train_f1)

        history["valid_loss"].append(valid_loss)
        history["valid_accuracy"].append(valid_metrics["accuracy"])
        history["valid_precision_macro"].append(
            valid_metrics["precision_macro"]
        )
        history["valid_recall_macro"].append(
            valid_metrics["recall_macro"]
        )
        history["valid_f1_macro"].append(
            valid_metrics["f1_macro"]
        )

        print(f"\nÉpoque {epoch + 1}/{num_epochs}")
        print("-" * 45)

        print(f"Train Loss       : {train_loss:.4f}")
        print(f"Train Accuracy   : {train_accuracy * 100:.2f}%")
        print(f"Train F1 Macro   : {train_f1:.4f}")

        print(f"Valid Loss       : {valid_loss:.4f}")
        print(
            f"Valid Accuracy   : "
            f"{valid_metrics['accuracy'] * 100:.2f}%"
        )
        print(f"Valid Precision : {valid_metrics['precision_macro']:.4f}")
        print(f"Valid Recall    : {valid_metrics['recall_macro']:.4f}")
        print(f"Valid F1 Macro  : {valid_metrics['f1_macro']:.4f}")

        # Sauvegarde systématique du meilleur modèle
        if valid_loss < best_valid_loss:

            best_valid_loss = valid_loss

            best_model_state = copy.deepcopy(
                model.state_dict()
            )

            checkpoint_path = save_checkpoint(
                model,
                optimizer,
                epoch + 1,
                best_valid_loss,
                history
            )

            epochs_without_improvement = 0

            print(f"Meilleur modèle sauvegardé : {checkpoint_path}")

        else:

            epochs_without_improvement += 1

            print(
                "Aucune amélioration : "
                f"{epochs_without_improvement}/{patience}"
            )

        # Arrêt anticipé
        if epochs_without_improvement >= patience:

            print("\nEarly stopping déclenché.")

            break

    # Restauration des meilleurs poids
    model.load_state_dict(best_model_state)

    elapsed_time = time.time() - start_time

    print("\n" + "=" * 60)
    print("ENTRAÎNEMENT TERMINÉ")
    print("=" * 60)

    print(f"Meilleure validation loss : {best_valid_loss:.4f}")
    print(f"Temps total : {elapsed_time / 60:.2f} minutes")

    print(
        f"Checkpoint : {ARTIFACTS_DIR / MODEL_FILENAME}"
    )

    # Sauvegarde de l'historique
    history_path = (
        ARTIFACTS_DIR / "mobilenet_training_history.json"
    )

    with open(history_path, "w", encoding="utf-8") as file:
        json.dump(history, file, indent=4)

    print(f"Historique sauvegardé : {history_path}")

    return model, history


# 9. POINT D'ENTRÉE

if __name__ == "__main__":

    train_model()
