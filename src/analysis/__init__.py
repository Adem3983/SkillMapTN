"""SKILLMAP TN - Membre 4 : analyse du marché et skill gap."""
from .market import (
    analyze_market,
    charger_offres_csv,
    demande_competences,
    frequences_competences,
    offres_depuis_jobs,
)
from .skill_gap import calculate_skill_gap, calculer_skill_gap, formater_recommandations

__all__ = [
    "analyze_market",
    "calculate_skill_gap",
    "calculer_skill_gap",
    "charger_offres_csv",
    "demande_competences",
    "formater_recommandations",
    "frequences_competences",
    "offres_depuis_jobs",
]
