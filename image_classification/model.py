
import torch
import torch.nn as nn

from config.config import NUM_CLASSES


class FruitCNN(nn.Module):
    """
    Réseau de neurones convolutif pour
    la classification de 56 classes de fruits.
    """

    def __init__(self, num_classes=NUM_CLASSES):
        super(FruitCNN, self).__init__()

        # Bloc convolutif 1
        self.block1 = nn.Sequential(
            nn.Conv2d(
                in_channels=3,
                out_channels=32,
                kernel_size=3,
                padding=1
            ),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2)
        )

        # Bloc convolutif 2
        self.block2 = nn.Sequential(
            nn.Conv2d(
                in_channels=32,
                out_channels=64,
                kernel_size=3,
                padding=1
            ),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2)
        )

        # Bloc convolutif 3
        self.block3 = nn.Sequential(
            nn.Conv2d(
                in_channels=64,
                out_channels=128,
                kernel_size=3,
                padding=1
            ),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2)
        )

        # Réduction des dimensions spatiales
        self.adaptive_pool = nn.AdaptiveAvgPool2d((4, 4))

        # Classification
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 256),
            nn.ReLU(),
            nn.Dropout(p=0.5),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):

        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)

        x = self.adaptive_pool(x)

        x = self.classifier(x)

        return x
