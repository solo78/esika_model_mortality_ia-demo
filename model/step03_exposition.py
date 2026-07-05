"""
Étape 3 — Exposition au risque.

Référence : specifications/spec_model.md, section 4, "Étape 3".
Test unitaire associé : section 7, T1.
"""
from __future__ import annotations

import numpy as np


def exposition_actuarielle(n_t, n_t1, d_t):
    """Estimateur actuariel de l'exposition au risque (spec étape 3, formule
    retenue) :

        exp_x^t = (n_x^t + n_x^{t+1} + d_x^t) / 2

    Équivalent à exp_x^t = n_x^t + (tr_x^t - c_x^t) / 2 via la relation de
    chaînage de l'étape 2 (vérifié par le test T1).
    """
    n_t = np.asarray(n_t, dtype=float)
    n_t1 = np.asarray(n_t1, dtype=float)
    d_t = np.asarray(d_t, dtype=float)
    return (n_t + n_t1 + d_t) / 2.0


def exposition_actuarielle_forme_tr_c(n_t, tr_moins_c):
    """Forme équivalente exp_x^t = n_x^t + (tr_x^t - c_x^t)/2, utile lorsque
    (tr - c) est disponible ou reconstitué via la relation de chaînage (spec
    étape 2 / étape 3).
    """
    n_t = np.asarray(n_t, dtype=float)
    tr_moins_c = np.asarray(tr_moins_c, dtype=float)
    return n_t + tr_moins_c / 2.0


def estimateur_kaplan_meier(L_j, D_j):
    """Estimateur de Kaplan-Meier (spec étape 3, formule documentée) :

        Ŝ_KM(t) = Π_{j=1}^{n} (L_j - D_j) / L_j = Π_j (1 - q̂_j)

    NOTE: présenté dans le mémoire mais NON utilisé dans le pipeline retenu
    (l'estimateur actuariel ci-dessus est la cible d'implémentation, cf. spec
    étape 3 : "Le mémoire présente KM mais ne l'utilise pas"). Fourni ici
    uniquement à titre de documentation / alternative.
    """
    L_j = np.asarray(L_j, dtype=float)
    D_j = np.asarray(D_j, dtype=float)
    q_j = D_j / L_j
    return float(np.prod(1.0 - q_j))
