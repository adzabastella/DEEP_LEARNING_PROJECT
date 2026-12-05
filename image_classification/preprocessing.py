
from PIL import Image
from torchvision import transforms

from config.config import (
    IMAGE_SIZE,
    NORMALIZE_MEAN,
    NORMALIZE_STD
)


class Letterbox:
    """
    Redimensionne une image en conservant ses proportions,
    puis ajoute du padding pour obtenir une taille fixe.
    """

    def __init__(self, size, fill=(124, 116, 104)):
        self.height, self.width = size
        self.fill = fill

    def __call__(self, image):

        image = image.convert("RGB")

        original_width, original_height = image.size

        # Calcul du facteur de redimensionnement
        scale = min(
            self.width / original_width,
            self.height / original_height
        )

        new_width = max(1, round(original_width * scale))
        new_height = max(1, round(original_height * scale))

        # Redimensionnement sans déformation
        resized_image = image.resize(
            (new_width, new_height),
            Image.Resampling.BILINEAR
        )

        # Création du fond
        canvas = Image.new(
            "RGB",
            (self.width, self.height),
            self.fill
        )

        # Centrage de l'image
        left = (self.width - new_width) // 2
        top = (self.height - new_height) // 2

        canvas.paste(resized_image, (left, top))

        return canvas


def get_transforms(partition):
    """
    Retourne les transformations adaptées à chaque partition.

    train : transformations avec augmentation des données.
    valid/test : transformations sans augmentation.
    """

    if partition not in ["train", "valid", "test"]:
        raise ValueError(
            "La partition doit être 'train', 'valid' ou 'test'."
        )

    if partition == "train":

        transform = transforms.Compose([
            Letterbox(IMAGE_SIZE),

            # Augmentation des données
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(
                degrees=10,
                fill=(124, 116, 104)
            ),

            # Conversion en tenseur
            transforms.ToTensor(),

            # Normalisation
            transforms.Normalize(
                mean=NORMALIZE_MEAN,
                std=NORMALIZE_STD
            )
        ])

    else:

        transform = transforms.Compose([
            Letterbox(IMAGE_SIZE),

            transforms.ToTensor(),

            transforms.Normalize(
                mean=NORMALIZE_MEAN,
                std=NORMALIZE_STD
            )
        ])

    return transform
