"""
Étape 5 — Lissage Whittaker-Henderson à une dimension.

Référence : specifications/spec_model.md, section 4, "Étape 5".
Test unitaire associé : section 7, T4.

# HYPOTHÈSE: la spec (zone d'ombre Z4) indique que le mémoire ne donne pas la
# forme matricielle de résolution du critère M = F + h*S. On retient ici la
# forme standard (quadratique, fermée) de la littérature actuarielle pour le
# lissage de Whittaker-Henderson, qui est la mise en œuvre canonique du
# critère décrit dans la spec :
#
#   q_lisse = (W + h * Kz^T @ Kz)^{-1} @ W @ q_brut
#
# où W = diag(w_i) (poids = part d'exposition) et Kz est la matrice des
# différences finies d'ordre z (Kz @ q donne les Δ^z q).
"""
from __future__ import annotations

import numpy as np


def matrice_differences(n: int, z: int) -> np.ndarray:
    """Matrice des différences finies d'ordre z sur un vecteur de taille n.

    Kz de taille (n-z, n). Pour z=1 : Δ^1 q_i = q_{i+1} - q_i (spec étape 5,
    "z le premier paramètre... Δ^1 correspond à la différence avant d'ordre
    un").
    """
    K = np.eye(n)
    for _ in range(z):
        K = np.diff(K, axis=0)
    return K


def whittaker_henderson_1d(q_brut: np.ndarray, poids: np.ndarray, h: float,
                            z: int = 1) -> np.ndarray:
    """Lissage de Whittaker-Henderson à une dimension (spec étape 5).

    Critère minimisé : M = F + h*S avec

        F = Σ w_i (q̂_i - q_i^lissé)²                         (fidélité)
        S = Σ (Δ^z q_i^lissé)²                                 (régularité)

    q_brut : vecteur des taux bruts par âge (ordonné par âge croissant, sans
        trou).
    poids : w_i = E_i / Σ_j E_j (part d'exposition par âge, spec étape 5).
    h : paramètre d'arbitrage fidélité/régularité (spec paramètre P2).
    z : ordre des différences du critère de régularité (spec paramètre P1,
        z=1 retenu dans le mémoire).
    """
    q_brut = np.asarray(q_brut, dtype=float)
    poids = np.asarray(poids, dtype=float)
    n = len(q_brut)
    W = np.diag(poids)
    Kz = matrice_differences(n, z)
    A = W + h * (Kz.T @ Kz)
    b = W @ q_brut
    q_lisse = np.linalg.solve(A, b)
    return q_lisse


def chi2_validation_lissage(l_x: np.ndarray, q_x: np.ndarray, q_hat_x: np.ndarray) -> float:
    """Statistique du chi² de validation du lissage (spec étape 5) :

        X²_empirique = Σ_{x=age_min}^{age_max} (l_x*q_x - l_x*q̂_x)² / (l_x*q̂_x)

    l_x : effectif/exposition à l'âge x.
    # HYPOTHÈSE: l_x n'est pas défini explicitement dans le mémoire pour cette
    # statistique (spec zone d'ombre Z4) ; on retient l'interprétation la plus
    # standard : l'effectif ou l'exposition à l'âge x (cohérent avec la
    # pondération w_i = E_i/ΣE_j utilisée par ailleurs dans la même étape).
    q_x : taux bruts observés.
    q_hat_x : taux lissés (courbe candidate).
    """
    l_x = np.asarray(l_x, dtype=float)
    q_x = np.asarray(q_x, dtype=float)
    q_hat_x = np.asarray(q_hat_x, dtype=float)
    deces_observes = l_x * q_x
    deces_lisses = l_x * q_hat_x
    with np.errstate(divide="ignore", invalid="ignore"):
        termes = np.where(deces_lisses > 0,
                           (deces_observes - deces_lisses) ** 2 / deces_lisses,
                           0.0)
    return float(np.sum(termes))


def choisir_h(q_brut: np.ndarray, poids: np.ndarray, l_x: np.ndarray,
              candidats_h: np.ndarray, seuil_chi2: float, z: int = 1) -> float:
    """Recherche du paramètre h (spec étape 5, paramètre P2) : plus petit h,
    parmi une grille de candidats croissants, pour lequel le test du chi²
    valide H0 (courbe lissée ~ loi brute), c'est-à-dire chi2 <= seuil_chi2.

    # HYPOTHÈSE: le mémoire décrit un processus manuel "pas à pas" de
    # resserrement d'intervalle (cf. spec zone d'ombre Z4). On implémente ici
    # une recherche sur grille ordonnée, formalisation algorithmique directe et
    # reproductible de ce processus, conforme au principe décrit ("le paramètre
    # h retenu est celui qui permet d'avoir une loi ... assez lisse ... et
    # suffisamment proche ... de la loi brute").
    """
    candidats_h = np.sort(np.asarray(candidats_h, dtype=float))
    for h in candidats_h:
        q_lisse = whittaker_henderson_1d(q_brut, poids, h, z=z)
        stat = chi2_validation_lissage(l_x, q_brut, q_lisse)
        if stat <= seuil_chi2:
            return float(h)
    raise ValueError("Aucun candidat h ne valide le test du chi2 pour le seuil donné.")
