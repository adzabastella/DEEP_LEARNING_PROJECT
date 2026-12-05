
from pathlib import Path
import re

from PIL import Image
from torch.utils.data import Dataset

from config.config import RAW_DATA_DIR, PARTITIONS
from image_classification.preprocessing import get_transforms


class FruitDataset(Dataset):
    """
    Dataset PyTorch pour la classification des fruits.
    Chaque image est associée à un class_id.
    """

    def __init__(self, partition, transform=None):

        if partition not in PARTITIONS:
            raise ValueError(
                f"Partition invalide : {partition}"
            )

        self.partition = partition

        self.image_dir = RAW_DATA_DIR / partition / "images"
        self.label_dir = RAW_DATA_DIR / partition / "labels"

        self.transform = (
            transform if transform is not None
            else get_transforms(partition)
        )

        self.samples = []

        image_extensions = [".jpg", ".jpeg", ".png"]

        image_paths = sorted(
            path for path in self.image_dir.iterdir()
            if path.suffix.lower() in image_extensions
        )

        for image_path in image_paths:

            label_path = self.label_dir / f"{image_path.stem}.txt"

            if not label_path.exists():
                raise FileNotFoundError(
                    f"Annotation introuvable : {label_path}"
                )

            content = label_path.read_text(encoding="utf-8")

            id_match = re.search(
                r"^\s*(\d+)",
                content,
                re.MULTILINE
            )

            name_match = re.search(
                r"^\s*#\s*class_name\s*:\s*(.+?)\s*$",
                content,
                re.MULTILINE
            )

            if not id_match or not name_match:
                raise ValueError(
                    f"Annotation invalide : {label_path}"
                )

            class_id = int(id_match.group(1))
            class_name = name_match.group(1).strip()

            self.samples.append({
                "image_path": image_path,
                "class_id": class_id,
                "class_name": class_name
            })

        if not self.samples:
            raise ValueError(
                f"Aucune image trouvée dans {self.image_dir}"
            )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):

        sample = self.samples[index]

        image_path = sample["image_path"]

        with Image.open(image_path) as image:
            image = image.convert("RGB")

        if self.transform:
            image = self.transform(image)

        label = sample["class_id"]

        return image, label
