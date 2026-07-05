"""
Étape 13 — Suivi dynamique de l'ajustement à la référence de mortalité.

Référence : specifications/spec_model.md, section 4, "Étape 13".

Aucun test unitaire dédié n'est proposé en section 7 pour cette étape.

# HYPOTHÈSE: la spec (zone d'ombre Z18) indique que la variante exacte du test
# de Dixon (Q de Dixon), le seuil critique et la taille d'échantillon ne sont
# pas précisés dans le mémoire. On retient ici la variante la plus simple et la
# plus répandue du test de Dixon (Q de Dixon, r10, adaptée aux petits
# échantillons), avec des valeurs critiques usuelles à 95% (Rorabacher, 1991),
# à ajuster/paramétrer selon le contexte réel — décision la plus standard pour
# ce type de détection d'outlier en actuariat.
"""
from __future__ import annotations

import numpy as np


def smr_annuel(D_t, L_t, q_ref_t) -> float:
    """Indice SMR annuel (spec étape 13, point 2) :

        SMR_t = Σ_x D_{x,t} / Σ_x ( -L_{x,t} * ln(1 - q_ref_x(t)) )
    """
    D_t = np.asarray(D_t, dtype=float)
    L_t = np.asarray(L_t, dtype=float)
    q_ref_t = np.asarray(q_ref_t, dtype=float)
    deces_attendus = np.sum(-L_t * np.log(1.0 - q_ref_t))
    return float(np.sum(D_t) / deces_attendus)


# Valeurs critiques usuelles du Q de Dixon (Rorabacher, 1991) au seuil 95%,
# pour la détection d'un outlier parmi n valeurs (n de 3 à 30).
_Q_CRITIQUE_95 = {
    3: 0.970, 4: 0.829, 5: 0.710, 6: 0.628, 7: 0.569, 8: 0.608, 9: 0.564,
    10: 0.530, 15: 0.475, 20: 0.450, 25: 0.437, 30: 0.412,
}


def calculer_test_dixon(valeurs, seuil: float = 0.95) -> dict:
    """Test de Dixon (Q de Dixon) pour détecter une valeur non représentative
    parmi les valeurs extrêmes d'une distribution (spec étape 13, point 3).

    valeurs : historique des SMR_t des n dernières années (y compris l'année
    en cours à tester).
    """
    if seuil != 0.95:
        raise NotImplementedError("Seules les valeurs critiques a 95% sont fournies.")
    v = np.sort(np.asarray(valeurs, dtype=float))
    n = len(v)
    if n < 3:
        raise ValueError("Le test de Dixon nécessite au moins 3 valeurs.")
    etendue = v[-1] - v[0]
    if etendue == 0:
        return {"Q_min": 0.0, "Q_max": 0.0, "outlier_detecte": False}
    q_min = (v[1] - v[0]) / etendue     # candidat outlier = plus petite valeur
    q_max = (v[-1] - v[-2]) / etendue   # candidat outlier = plus grande valeur

    n_table = max(k for k in _Q_CRITIQUE_95 if k <= n)
    q_critique = _Q_CRITIQUE_95[n_table]

    return {
        "Q_min": float(q_min), "Q_max": float(q_max), "Q_critique": q_critique,
        "outlier_detecte": bool(q_min > q_critique or q_max > q_critique),
    }


def decision_suivi(smr_annee_courante: float, historique_smr,
                     smr_global_precedent: float, smr_global_nouveau: float,
                     seuil_ecart_global: float) -> str:
    """Procédure de décision du suivi dynamique (spec étape 13, point 4) :

        - Dixon non significatif -> conserver.
        - Dixon significatif -> recalculer le SMR global ;
            - si |écart relatif| > seuil -> repositionnement complet ;
            - sinon -> conserver.

    Retourne : "conserver" | "repositionner".
    """
    resultat_dixon = calculer_test_dixon(np.append(np.asarray(historique_smr, dtype=float),
                                                     smr_annee_courante))
    if not resultat_dixon["outlier_detecte"]:
        return "conserver"

    ecart_relatif = abs(smr_global_nouveau - smr_global_precedent) / smr_global_precedent
    if ecart_relatif > seuil_ecart_global:
        return "repositionner"
    return "conserver"
