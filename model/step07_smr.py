"""
Étape 7 — Méthode 1 : SMR (Standardized Mortality Ratio).

Référence : specifications/spec_model.md, section 4, "Étape 7".
Test unitaire associé : section 7, T5.
"""
from __future__ import annotations

import numpy as np

from model.common import q_to_phi


def calculer_smr(D_obs, L, q_ref) -> float:
    """Estimation du SMR (spec étape 7) :

        SMR = Σ_{(x*,t*)} D_{x*,t*} / Σ_{(x*,t*)} ( -L_{x*,t*} * ln(1 - q_ref_{x*}(t*)) )

    D_obs, L, q_ref : tableaux alignés sur la même plage d'âges x* et
    d'années t* (spec paramètres P4, P5).
    """
    D_obs = np.asarray(D_obs, dtype=float)
    L = np.asarray(L, dtype=float)
    q_ref = np.asarray(q_ref, dtype=float)
    phi_ref = q_to_phi(q_ref)
    deces_attendus = np.sum(L * phi_ref)
    return float(np.sum(D_obs) / deces_attendus)


def table_smr(smr: float, q_ref) -> np.ndarray:
    """Reconstruction de la table par la méthode SMR (spec étape 7) :

        q̂_x(t) = SMR * q_ref_x(t)     pour x in [30;130], t in [2007;2060]

    Cas particulier (spec) : plafonner q̂ à 1 (impossible mathématiquement
    au-delà, robustesse numérique).
    """
    q_ref = np.asarray(q_ref, dtype=float)
    q_hat = smr * q_ref
    return np.clip(q_hat, 0.0, 1.0)


def variance_smr(smr: float, deces_attendus: float) -> float:
    """Variance approchée du SMR (Kahn & Sempos, spec étape 7) :

        var(SMR) ≈ SMR / E    (E = décès attendus)
    """
    return float(smr / deces_attendus)


def intervalle_confiance_smr(D: float, E: float, u_alpha_sur_2: float) -> tuple:
    """Intervalle de confiance de Byar pour le SMR (spec étape 7).

    # HYPOTHÈSE: la spec (zone d'ombre Z8) signale que le signe imprimé dans le
    # mémoire pour la borne supérieure ("-" devant u) diffère de la forme
    # standard de Byar (Breslow & Day, 1987), qui comporte un "+". On retient
    # ici la forme standard, plus conservatrice (intervalle plus large) :
    #
    #   borne_inf = (D/E) * (1 - 1/(9D) - u/(3*sqrt(D)))^3
    #   borne_sup = ((D+1)/E) * (1 - 1/(9(D+1)) + u/(3*sqrt(D+1)))^3
    """
    borne_inf = (D / E) * (1.0 - 1.0 / (9.0 * D) - u_alpha_sur_2 / (3.0 * np.sqrt(D))) ** 3
    borne_sup = ((D + 1) / E) * (1.0 - 1.0 / (9.0 * (D + 1)) + u_alpha_sur_2 / (3.0 * np.sqrt(D + 1))) ** 3
    return float(borne_inf), float(borne_sup)
