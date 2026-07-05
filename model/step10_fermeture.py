"""
Étape 10 — Fermeture de table (Denuit & Goderniaux).

Référence : specifications/spec_model.md, section 4, "Étape 10".
Test unitaire associé : section 7, T9.
"""
from __future__ import annotations

import numpy as np


def fermeture_denuit_goderniaux(q_85: float, x, x_max: float = 130.0,
                                  x_fermeture: float = 85.0) -> np.ndarray:
    """Fermeture de table log-quadratique contrainte de Denuit & Goderniaux
    (spec étape 10, formule finale appliquée au-delà de l'âge de fermeture) :

        ln(q̂_x) = ln(q̂_85) * ( (x_max - x) / (x_max - 85) )²    pour x > 85

    Contraintes vérifiées par construction : q̂_{x_max} = 1 (exp(0)=1) et
    continuité en x = 85 (le facteur vaut 1 en x=85).

    x : tableau des âges > x_fermeture (85) à compléter, <= x_max (130).
    """
    x = np.asarray(x, dtype=float)
    facteur = ((x_max - x) / (x_max - x_fermeture)) ** 2
    return np.exp(np.log(q_85) * facteur)


def fermeture_calendaire_derive(projeter_fn, phi_x_t0, phi_ref, t0, t_max):
    """Fermeture pour la dimension "années calendaires" (méthode Dérive
    uniquement, spec étape 10a) : reproduction de l'estimation en continuant
    l'application des dérives jusqu'à t_max (délègue à
    step09_derive.projeter_table_moment, passée en paramètre pour éviter une
    dépendance circulaire entre modules).
    """
    return projeter_fn(phi_x_t0, phi_ref, t0, t_max)


# --- Annexe : méthode alternative de Coale-Kisker (non retenue, documentée) ---

def coale_kisker_k80(mu_80: float, mu_65: float) -> float:
    """k_80 = ln(mu_80 / mu_65) / 15 (annexe 1 du mémoire, spec étape 10)."""
    return float(np.log(mu_80 / mu_65) / 15.0)


def coale_kisker_pente_s(mu_79: float, mu_110: float, k_80: float) -> float:
    """s = -( ln(mu_79/mu_110) + 31*k_80 ) / 465 (annexe 1 du mémoire)."""
    return float(-(np.log(mu_79 / mu_110) + 31.0 * k_80) / 465.0)


def coale_kisker_mu(mu_79: float, x, k_80: float, s: float) -> np.ndarray:
    """mu_{x,t} = mu_{x-1,t} * exp(k_80 + s*(x-80)), pour x in [80, 109]
    (annexe 1 du mémoire, forme récursive appliquée itérativement à partir de
    mu_79)."""
    x = np.asarray(x, dtype=int)
    mu = np.empty(len(x), dtype=float)
    mu_precedent = mu_79
    for i, age in enumerate(x):
        mu_precedent = mu_precedent * np.exp(k_80 + s * (age - 80))
        mu[i] = mu_precedent
    return mu
