"""
Étape 8 — Méthode 2 : Logit (modèle relationnel de Brass, 2 paramètres).

Référence : specifications/spec_model.md, section 4, "Étape 8".
Test unitaire associé : section 7, T6.
"""
from __future__ import annotations

import numpy as np

from model.common import logit, expit


def estimer_parametres_logit(q_obs, q_ref, poids=None) -> tuple[float, float]:
    """Estime (alpha, beta) du modèle relationnel de Brass par moindres carrés
    pondérés sur les logits (spec étape 8) :

        lg(q_{x,t}) = alpha * lg(q_ref_{x,t}) + beta + epsilon_{x,t}

    # HYPOTHÈSE: la spec (zone d'ombre Z2) signale que le critère annoncé dans
    # le mémoire (Σ|L*(q - q̂)| -> min, une norme L1 pondérée sur les TAUX) est
    # incohérent avec les formules explicites imprimées (qui ressemblent à des
    # MCO sur des quantités mal définies : produits q*q̂ au lieu des logits,
    # pondération L incohérente). On retient ici l'implémentation la plus
    # standard et la plus robuste pour ce type de modèle relationnel : des
    # moindres carrés ordinaires PONDÉRÉS PAR L'EXPOSITION sur les LOGITS (et
    # non sur les taux bruts), cohérente avec la définition même du modèle de
    # Brass (relation supposée linéaire sur les logits, pas sur les taux).
    #
    # HYPOTHÈSE: la spec (zone d'ombre Z1) signale une inversion apparente des
    # rôles de alpha et beta entre la définition du modèle
    # (lg(q) = alpha*lg(q_ref) + beta) et la formule de reconstruction imprimée
    # dans le mémoire. On retient la forme cohérente avec la définition du
    # modèle : q̂ = expit(alpha*lg(q_ref) + beta) (voir table_logit ci-dessous).

    poids : pondération par l'exposition (spec §8, "pondérée par l'exposition
        au risque"). Si None, poids uniformes (non pondéré).
    """
    y = logit(np.asarray(q_obs, dtype=float))
    z = logit(np.asarray(q_ref, dtype=float))
    if poids is None:
        poids = np.ones_like(y)
    else:
        poids = np.asarray(poids, dtype=float)

    z_bar = np.average(z, weights=poids)
    y_bar = np.average(y, weights=poids)
    cov_zy = np.average((z - z_bar) * (y - y_bar), weights=poids)
    var_z = np.average((z - z_bar) ** 2, weights=poids)

    alpha = cov_zy / var_z
    beta = y_bar - alpha * z_bar
    return float(alpha), float(beta)


def table_logit(alpha: float, beta: float, q_ref) -> np.ndarray:
    """Reconstruction de la table par la méthode Logit (spec étape 8) :

        q̂_x(t) = expit(alpha * lg(q_ref_x(t)) + beta)
                = exp(alpha*lg(q_ref)+beta) / (1 + exp(alpha*lg(q_ref)+beta))
    """
    q_ref = np.asarray(q_ref, dtype=float)
    z = logit(q_ref)
    return expit(alpha * z + beta)


def choisir_plage_ages_communs(ages_disponibles, ages_reference, effectifs) -> tuple[int, int]:
    """Détermine la plage d'âges communs x* utilisée pour l'estimation (spec
    étape 8) :

        x* = [ max(min{x: L_x != 0}, min(x_ref)) ; min(max{x: L_x != 0}, max(x_ref)) ]
    """
    ages_disponibles = np.asarray(ages_disponibles)
    ages_reference = np.asarray(ages_reference)
    effectifs = np.asarray(effectifs, dtype=float)
    ages_non_nuls = ages_disponibles[effectifs != 0]
    borne_inf = max(ages_non_nuls.min(), ages_reference.min())
    borne_sup = min(ages_non_nuls.max(), ages_reference.max())
    return int(borne_inf), int(borne_sup)
