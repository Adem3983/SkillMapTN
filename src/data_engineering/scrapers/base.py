"""Interface commune des sources.

Une source produit des Item UN PAR UN (generateur) : chaque annonce traverse le pipeline
des sa reception.
"""
from dataclasses import dataclass, field


@dataclass
class Item:
    kind: str                  # "annonce" | "vu" | "rejet" | "attente" | "erreur"
    key: str = ""              # identifiant stable dans la source (URL le plus souvent)
    raw: dict = field(default_factory=dict)
    message: str = ""


class Source:
    name = "base"

    def __init__(self):
        # Renseignes pendant fetch() ; utilises pour desactiver les annonces disparues
        self.listing_complete = False
        self.listed_keys = set()
        self.connection_errors = []

    def fetch(self, known_keys):
        """known_keys : cles dont le detail est deja en base."""
        raise NotImplementedError
