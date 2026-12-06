
from pathlib import Path

"""Chemins utilisés par les scripts de figures."""

RACINE = Path(__file__).resolve().parent.parent
DOSSIER_FIGURES = RACINE / "figures"
DOSSIER_FIGURES.mkdir(exist_ok=True)


def chemin_figure(nom_fichier):
    """Chemin complet d'une figure dans le dossier `figures/`."""
    return DOSSIER_FIGURES / nom_fichier