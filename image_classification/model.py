
import torch
import torch.nn as nn

from torchvision.models import (
    mobilenet_v3_small,
    MobileNet_V3_Small_Weights
)

from config.config import NUM_CLASSES


class FruitCNN(nn.Module):
    """
    CNN classique utilisé comme modèle de référence.
    Classification de 56 classes de fruits.
    """

    def __init__(self, num_classes=NUM_CLASSES):
        super().__init__()

        self.block1 = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self.block2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self.block3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self.adaptive_pool = nn.AdaptiveAvgPool2d((4, 4))

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.adaptive_pool(x)
        return self.classifier(x)


class FruitMobileNetV3Small(nn.Module):
    """
    MobileNetV3-Small préentraîné sur ImageNet.

    Le classifieur original à 1000 classes est remplacé
    par une couche adaptée aux 56 classes de fruits.
    """

    def __init__(
        self,
        num_classes=NUM_CLASSES,
        pretrained=True
    ):
        super().__init__()

        weights = (
            MobileNet_V3_Small_Weights.DEFAULT
            if pretrained else None
        )

        self.backbone = mobilenet_v3_small(
            weights=weights
        )

        input_features = (
            self.backbone.classifier[-1].in_features
        )

        self.backbone.classifier[-1] = nn.Linear(
            input_features,
            num_classes
        )

    def freeze_backbone(self):
        """
        Gèle les couches d'extraction des caractéristiques.
        Seul le classifieur est entraîné.
        """

        for parameter in self.backbone.features.parameters():
            parameter.requires_grad = False

        for parameter in self.backbone.classifier.parameters():
            parameter.requires_grad = True

    def unfreeze_last_blocks(self, n_blocks=2):
        """
        Dégèle les derniers blocs du backbone pour
        permettre un ajustement fin du modèle.
        """

        for parameter in self.backbone.features.parameters():
            parameter.requires_grad = False

        blocks = list(self.backbone.features.children())

        for block in blocks[-n_blocks:]:
            for parameter in block.parameters():
                parameter.requires_grad = True

        for parameter in self.backbone.classifier.parameters():
            parameter.requires_grad = True

    def forward(self, x):
        return self.backbone(x)
