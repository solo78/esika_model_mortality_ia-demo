"""
Étape 4 — Taux bruts de mortalité (estimateur de Hoem / actuariel).

Référence : specifications/spec_model.md, section 4, "Étape 4".
Test unitaire associé : section 7, T2.
"""
from __future__ import annotations

import numpy as np


def taux_brut_hoem(D, E):
    """Estimateur de Hoem des taux bruts de mortalité (= estimateur du maximum
    de vraisemblance = estimateur de la méthode des moments), spec étape 4 :

        q̂_{x,t} = D_{x,t} / E_{x,t}

    Cas particulier (spec étape 4) : E_{x,t} = 0 => taux non défini (NaN),
    exclu des ajustements ultérieurs.
    """
    D = np.asarray(D, dtype=float)
    E = np.asarray(E, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        q = np.where(E > 0, D / E, np.nan)
    return q


def variance_taux_brut(q, L):
    """Variance de l'estimateur (loi de Bernoulli), utilisée pour identifier
    les zones instables (spec étape 4) :

        var(q̂_{x,t}) = q_{x,t} * (1 - q_{x,t}) / L_{x,t}
    """
    q = np.asarray(q, dtype=float)
    L = np.asarray(L, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        var = np.where(L > 0, q * (1.0 - q) / L, np.nan)
    return var
