"""
Fonctions communes utilisées par plusieurs étapes de calcul : conversions
probabilité <-> force de mortalité (hypothèse H1) et fonctions logit / expit.

Référence : specifications/spec_model.md, section 3 "Hypothèses structurantes"
(H1) et section 4, formules utilisées par les étapes 7, 8, 9, 10, 11.
"""
from __future__ import annotations

import numpy as np


def q_to_phi(q):
    """Force de mortalité à partir de la probabilité annuelle de décès
    (hypothèse H1, spec section 3) :

        phi_x(t) = -ln(1 - q_x(t))
    """
    q = np.asarray(q, dtype=float)
    return -np.log(1.0 - q)


def phi_to_q(phi):
    """Probabilité annuelle de décès à partir de la force de mortalité
    (hypothèse H1, spec section 3) :

        q_x(t) = 1 - exp(-phi_x(t))
    """
    phi = np.asarray(phi, dtype=float)
    return 1.0 - np.exp(-phi)


def logit(p):
    """Fonction logit (spec étape 8) : lg(p) = ln(p / (1-p)), p in ]0,1[."""
    p = np.asarray(p, dtype=float)
    return np.log(p / (1.0 - p))


def expit(y):
    """Inverse du logit (fonction expit / sigmoïde, spec étape 8) :

        expit(y) = exp(y) / (1 + exp(y))
    """
    y = np.asarray(y, dtype=float)
    return np.exp(y) / (1.0 + np.exp(y))
