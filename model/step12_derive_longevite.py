"""
Étape 12 — Coefficients d'amélioration / dérive de longévité.

Référence : specifications/spec_model.md, section 4, "Étape 12".
Test unitaire associé : section 7, T12.
"""
from __future__ import annotations

import numpy as np


def coefficient_amelioration(q_x_t, q_x_t1):
    """Dérive de la mortalité à l'âge x d'une année t à la suivante (spec
    étape 12) :

        dérive_{x,t} = (q_{x,t+1} - q_{x,t}) / q_{x,t+1}

    Attendu : valeurs négatives à tout âge (amélioration continue de la
    survie).
    """
    q_x_t = np.asarray(q_x_t, dtype=float)
    q_x_t1 = np.asarray(q_x_t1, dtype=float)
    return (q_x_t1 - q_x_t) / q_x_t1
