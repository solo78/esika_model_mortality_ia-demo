"""
Étape 6 — Backtesting (validation rétroactive) et table du moment TG 03-12.

Référence : specifications/spec_model.md, section 4, "Étape 6".

Aucun test unitaire dédié n'est proposé en section 7 pour cette étape (elle
combine une comparaison numérique et une sélection qualitative de la table de
référence, non réductible à un test synthétique simple).
"""
from __future__ import annotations

import numpy as np
from scipy import optimize
from scipy.stats import chi2 as chi2_dist


def agreger_lois_par_exposition(q_lisses: dict, expositions: dict) -> np.ndarray:
    """Agrège plusieurs lois lissées annuelles par moyenne pondérée par
    l'exposition (spec étape 6, point 1) :

        q̄_x = Σ_t E_{x,t} * q_x^lissé(t) / Σ_t E_{x,t}

    q_lisses : dict {annee: array des q lissés par âge}.
    expositions : dict {annee: array des expositions par âge}, mêmes clés/tailles.
    """
    annees = sorted(q_lisses.keys())
    q_stack = np.stack([np.asarray(q_lisses[t], dtype=float) for t in annees])
    e_stack = np.stack([np.asarray(expositions[t], dtype=float) for t in annees])
    numerateur = np.sum(e_stack * q_stack, axis=0)
    denominateur = np.sum(e_stack, axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(denominateur > 0, numerateur / denominateur, np.nan)


def test_chi2_backtesting(D_observes, E_annee_test, q_barre, seuil: float = 0.995) -> dict:
    """Test du chi² de validation rétroactive (backtesting), spec étape 6,
    point 2.

    Compare les décès réels D_observes de l'année de test aux décès théoriques
    E_annee_test * q_barre, au seuil de confiance donné (99,5 % dans le
    mémoire).
    """
    D_observes = np.asarray(D_observes, dtype=float)
    E = np.asarray(E_annee_test, dtype=float)
    q_barre = np.asarray(q_barre, dtype=float)
    deces_theoriques = E * q_barre
    with np.errstate(divide="ignore", invalid="ignore"):
        termes = np.where(deces_theoriques > 0,
                           (D_observes - deces_theoriques) ** 2 / deces_theoriques,
                           0.0)
    statistique = float(np.sum(termes))
    ddl = int(np.sum(deces_theoriques > 0))
    quantile = float(chi2_dist.ppf(seuil, df=ddl))
    return {
        "statistique_chi2": statistique,
        "quantile": quantile,
        "ddl": ddl,
        "H0_acceptee": statistique <= quantile,
    }


def calibrer_drift(D_observes, E_annee_test, q_barre, seuil: float = 0.995) -> float:
    """Calibre un coefficient de dérive (drift) multiplicatif uniforme appliqué
    à q_barre pour satisfaire le test du chi² du backtesting (spec étape 6,
    point 3).

    # HYPOTHÈSE: la spec (zone d'ombre Z5) indique que le mémoire ne fournit
    # aucune formule pour ce "drift" ("un coefficient de dérive sur la loi
    # obtenue qui nous permet de satisfaire ce critère"). On retient ici
    # l'interprétation la plus simple et la plus conservatrice : un coefficient
    # multiplicatif uniforme sur les q̄_x, calé par recherche de racine sur la
    # statistique du chi² jusqu'à passage sous le quantile au seuil demandé.

    Retourne le coefficient multiplicatif k tel que k * q_barre passe le test
    (ou le k le plus proche de 1 minimisant l'écart, si la recherche ne
    converge pas exactement sur la frontière du test).
    """
    D_observes = np.asarray(D_observes, dtype=float)
    E = np.asarray(E_annee_test, dtype=float)
    q_barre = np.asarray(q_barre, dtype=float)

    def ecart_au_seuil(k: float) -> float:
        resultat = test_chi2_backtesting(D_observes, E, k * q_barre, seuil=seuil)
        return resultat["statistique_chi2"] - resultat["quantile"]

    # Recherche de racine entre 0.5 et 2.0 (plage large mais bornée, coefficient
    # multiplicatif plausible pour un ajustement de mortalité).
    try:
        k = optimize.brentq(ecart_au_seuil, 0.5, 2.0)
    except ValueError:
        # Pas de changement de signe dans la plage : renvoyer le k, parmi une
        # grille de repli, qui minimise l'écart absolu au seuil.
        grille = np.linspace(0.5, 2.0, 301)
        ecarts = [abs(ecart_au_seuil(k)) for k in grille]
        k = float(grille[int(np.argmin(ecarts))])
    return float(k)
