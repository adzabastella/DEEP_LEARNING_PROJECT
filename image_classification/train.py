
import torch
import torch.nn as nn
import torch.optim as optim

from config.config import (
    DEVICE,
    LEARNING_RATE,
    RANDOM_SEED,
    NUM_EPOCHS,
    ARTIFACTS_DIR
)

from image_classification.model import FruitCNN


def initialize_training():

    # Reproductibilité
    torch.manual_seed(RANDOM_SEED)

    # Initialisation du modèle
    model = FruitCNN().to(DEVICE)

    # Fonction de perte
    criterion = nn.CrossEntropyLoss()

    # Optimiseur
    optimizer = optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    return model, criterion, optimizer


def train_one_epoch(model, train_loader, criterion, optimizer):

    model.train()

    running_loss = 0.0
    correct_predictions = 0
    total_samples = 0

    for images, labels in train_loader:

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)

        predictions = torch.argmax(outputs, dim=1)
        correct_predictions += (predictions == labels).sum().item()
        total_samples += labels.size(0)

    epoch_loss = running_loss / total_samples
    epoch_accuracy = correct_predictions / total_samples

    return epoch_loss, epoch_accuracy


def evaluate_one_epoch(model, valid_loader, criterion):

    model.eval()

    running_loss = 0.0
    correct_predictions = 0
    total_samples = 0

    with torch.no_grad():

        for images, labels in valid_loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)
            loss = criterion(outputs, labels)

            running_loss += loss.item() * images.size(0)

            predictions = torch.argmax(outputs, dim=1)
            correct_predictions += (predictions == labels).sum().item()
            total_samples += labels.size(0)

    epoch_loss = running_loss / total_samples
    epoch_accuracy = correct_predictions / total_samples

    return epoch_loss, epoch_accuracy


def train_model(
    model,
    train_loader,
    valid_loader,
    criterion,
    optimizer,
    num_epochs=NUM_EPOCHS,
    model_filename="best_fruit_cnn.pth"
):

    history = {
        "train_loss": [],
        "train_accuracy": [],
        "valid_loss": [],
        "valid_accuracy": []
    }

    # Évaluation initiale
    best_valid_loss, _ = evaluate_one_epoch(
        model, valid_loader, criterion
    )

    best_model_state = {
        key: value.detach().cpu().clone()
        for key, value in model.state_dict().items()
    }

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    best_model_path = ARTIFACTS_DIR / model_filename

    for epoch in range(num_epochs):

        train_loss, train_accuracy = train_one_epoch(
            model, train_loader, criterion, optimizer
        )

        valid_loss, valid_accuracy = evaluate_one_epoch(
            model, valid_loader, criterion
        )

        history["train_loss"].append(train_loss)
        history["train_accuracy"].append(train_accuracy)
        history["valid_loss"].append(valid_loss)
        history["valid_accuracy"].append(valid_accuracy)

        print(f"\nÉpoque [{epoch + 1}/{num_epochs}]")
        print(f"Train Loss      : {train_loss:.4f}")
        print(f"Train Accuracy  : {train_accuracy * 100:.2f}%")
        print(f"Valid Loss      : {valid_loss:.4f}")
        print(f"Valid Accuracy  : {valid_accuracy * 100:.2f}%")

        # Sauvegarde du meilleur modèle
        if valid_loss < best_valid_loss:

            best_valid_loss = valid_loss

            best_model_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }

            torch.save(best_model_state, best_model_path)

            print("Meilleur modèle sauvegardé.")

    # Restaurer les meilleurs poids
    model.load_state_dict(best_model_state)

    print("\nEntraînement terminé.")
    print(f"Meilleure perte de validation : {best_valid_loss:.4f}")
    print(f"Modèle sauvegardé : {best_model_path}")

    return model, history
