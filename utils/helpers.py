
import json

from config.config import ARTIFACTS_DIR


def read_json(filename, default=None):
    """Lit un fichier JSON du dossier artifacts ; retourne 'default' s'il n'existe pas."""

    path = ARTIFACTS_DIR / filename

    if not path.exists():
        return default

    with open(path, encoding="utf-8") as f:
        return json.load(f)
