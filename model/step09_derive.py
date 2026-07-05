"""
Étape 9 — Méthode 3 : Dérive (lissage Loess local par vraisemblance Poisson,
puis projection par les dérives de la table de référence).

Référence : specifications/spec_model.md, section 4, "Étape 9".
Tests unitaires associés : section 7, T7 (Loess) et T8 (application des
dérives).
"""
from __future__ import annotations

import numpy as np


def taux_central_mortalite(D_x, E_x):
    """Taux central de mortalité, maximum de vraisemblance sous le modèle de
    Poisson pour un seul point (spec étape 9b) :

        l(φ_x) = -E_x*φ_x + D_x*ln(φ_x)
        l'(φ_x) = 0  <=>  φ̂_x = D_x / E_x
    """
    D_x = np.asarray(D_x, dtype=float)
    E_x = np.asarray(E_x, dtype=float)
    return D_x / E_x


def poids_epanechnikov(u):
    """Noyau d'Epanechnikov (spec étape 9c) :

        W(u) = 0.75*(1 - u²) si |u| <= 1, 0 sinon
    """
    u = np.asarray(u, dtype=float)
    return np.where(np.abs(u) <= 1.0, 0.75 * (1.0 - u ** 2), 0.0)


def _ajustement_local_irls(x_i: float, xs: np.ndarray, D: np.ndarray, E: np.ndarray,
                            p: int, lam: int, max_iter: int = 100, tol: float = 1e-10):
    """Cœur de l'ajustement local par vraisemblance Poisson pondérée (Newton-
    Raphson / IRLS), factorisé pour être réutilisé à la fois par
    ajustement_local_loess_poisson (spec étape 9c, testé en T7) et par
    ajustement_local_avec_levier (calcul des degrés de liberté effectifs pour
    l'AIC, spec étape 9d).

    Retourne (beta, X, w_f, mu_f) : les coefficients convergés, la matrice de
    dessin locale, les poids du noyau et les décès attendus locaux ajustés
    (nécessaires au calcul de la valeur de levier).
    """
    xs = np.asarray(xs, dtype=float)
    D = np.asarray(D, dtype=float)
    E = np.asarray(E, dtype=float)

    demi_fenetre = (lam - 1) / 2.0
    u = (xs - x_i) / demi_fenetre
    poids = poids_epanechnikov(u)
    masque = poids > 0
    xs_f, D_f, E_f, w_f = xs[masque], D[masque], E[masque], poids[masque]

    ecarts = xs_f - x_i
    X = np.vstack([ecarts ** v for v in range(p + 1)]).T  # (m, p+1)

    beta = np.zeros(p + 1)
    somme_D, somme_E = np.sum(D_f), np.sum(E_f)
    if somme_D > 0 and somme_E > 0:
        beta[0] = np.log(somme_D / somme_E)

    mu_f = E_f * np.exp(X @ beta)
    for _ in range(max_iter):
        eta = X @ beta
        mu_f = E_f * np.exp(eta)  # décès attendus locaux sous le modèle courant
        gradient = X.T @ (w_f * (D_f - mu_f))
        hessienne = -(X.T * (w_f * mu_f)) @ X
        delta = np.linalg.solve(hessienne, -gradient)
        beta = beta + delta
        if np.max(np.abs(delta)) < tol:
            break

    return beta, X, w_f, mu_f


def ajustement_local_loess_poisson(x_i: float, xs: np.ndarray, D: np.ndarray,
                                    E: np.ndarray, p: int, lam: int,
                                    max_iter: int = 100, tol: float = 1e-10
                                    ) -> tuple[np.ndarray, float]:
    """Ajustement local par vraisemblance Poisson pondérée autour de x_i,
    méthode Loess (spec étape 9c).

    Modèle local : D_j ~ Poisson(E_j * exp(x_j^T beta)), avec expansion de
    Taylor x_j^T beta = beta_0 + beta_1*(x_j - x_i) + ... + beta_p*(x_j - x_i)^p.

    Résolution par Newton-Raphson (IRLS) de la log-vraisemblance locale
    pondérée L(beta | lambda, x_i) = Σ_j l(y_j, x_j^T beta) * w_j.

    p : degré du polynôme local (spec paramètre P8).
    lam : taille de la fenêtre (nombre d'observations), demi-fenêtre
        h=(lam-1)/2 (spec paramètre P9).

    Retourne (beta_hat, phi_hat) où phi_hat = exp(beta_hat[0]) = ϑ(x_i) estimé.
    """
    beta, _X, _w_f, _mu_f = _ajustement_local_irls(x_i, xs, D, E, p, lam, max_iter, tol)
    phi_hat = float(np.exp(beta[0]))
    return beta, phi_hat


def ajustement_local_avec_levier(x_i: float, xs: np.ndarray, D: np.ndarray,
                                  E: np.ndarray, p: int, lam: int,
                                  max_iter: int = 100, tol: float = 1e-10
                                  ) -> tuple[np.ndarray, float, float]:
    """Variante de ajustement_local_loess_poisson qui retourne en plus la
    valeur de levier (hat value) h_ii au point x_i, nécessaire au calcul des
    degrés de liberté effectifs du lisseur (spec étape 9d, ν = trace de la
    matrice de lissage, cf. critere_aic).

    # HYPOTHÈSE: la spec (zone d'ombre Z6) ne donne pas de formule pour les
    # degrés de liberté effectifs. On retient ici la formule usuelle des
    # lisseurs par vraisemblance locale (Loader, 1999, "Local Regression and
    # Likelihood") : au point central x_i (dont la ligne de la matrice de
    # dessin locale est [1,0,...,0] puisque l'écart x_i - x_i = 0), la valeur
    # de levier vaut :
    #
    #   h_ii = w_i * mu_i * [(X^T diag(w*mu) X)^{-1}]_{00}
    #
    # où w_i = W_epanechnikov(0) est le poids du noyau au centre et mu_i le
    # décès attendu local ajusté en x_i. La trace du lisseur (ν) est la somme
    # des h_ii sur tous les âges ajustés (cf. selectionner_p_lambda_par_aic).

    Retourne (beta_hat, phi_hat, h_ii).
    """
    beta, X, w_f, mu_f = _ajustement_local_irls(x_i, xs, D, E, p, lam, max_iter, tol)
    phi_hat = float(np.exp(beta[0]))

    information = (X.T * (w_f * mu_f)) @ X  # X^T diag(w*mu) X, au point convergé
    inverse_information = np.linalg.inv(information)
    poids_centre = float(poids_epanechnikov(0.0))
    mu_i = float(E[np.asarray(xs) == x_i][0]) * phi_hat
    h_ii = poids_centre * mu_i * inverse_information[0, 0]
    return beta, phi_hat, float(h_ii)


def lisser_table_moment_loess(xs: np.ndarray, D: np.ndarray, E: np.ndarray,
                               p: int, lam: int) -> np.ndarray:
    """Applique l'ajustement local Loess (spec étape 9c) à chaque âge de la
    table du moment, pour produire la surface lissée complète φ̂_x.

    xs, D, E : tableaux alignés par âge (table du moment agrégée, spec étape
    9a). Retourne phi_hat, tableau de même taille que xs.
    """
    xs = np.asarray(xs, dtype=float)
    phi_hat = np.empty(len(xs))
    for i, x_i in enumerate(xs):
        _, phi_hat[i] = ajustement_local_loess_poisson(x_i, xs, D, E, p, lam)
    return phi_hat


def selectionner_p_lambda_par_aic(xs: np.ndarray, D: np.ndarray, E: np.ndarray,
                                   candidats_p, candidats_lambda) -> tuple[dict, list[dict]]:
    """Sélection du degré p et de la taille de fenêtre lambda par minimisation
    de l'AIC (spec étape 9d, paramètres P8/P9) :

        AIC = Σ Déviance + 2*ν     (critere_aic, ν = degrés de liberté effectifs)

    Pour chaque couple (p, lambda) candidat, ajuste le modèle à chaque âge de
    la table du moment, calcule la déviance totale et la somme des valeurs de
    levier (ν), puis retient le couple minimisant l'AIC.

    # HYPOTHÈSE: le mémoire recommande de choisir l'AIC "à un minimum ou un
    # plateau après une forte descente" (Cleveland & Devlin) — un choix
    # qualitatif/graphique. On retient ici le minimum strict de la grille de
    # candidats, formalisation directe et reproductible de cette
    # recommandation.

    Retourne (meilleur, tous_les_resultats) où meilleur est le dict du couple
    optimal {"p", "lambda", "AIC", "degres_liberte", "deviance", "phi_hat"}.
    """
    xs = np.asarray(xs, dtype=float)
    D = np.asarray(D, dtype=float)
    E = np.asarray(E, dtype=float)

    resultats = []
    for p in candidats_p:
        for lam in candidats_lambda:
            if lam < p + 2:
                continue  # fenêtre trop petite pour identifier le polynôme
            phi_hat = np.empty(len(xs))
            leviers = np.empty(len(xs))
            for i, x_i in enumerate(xs):
                _, phi_hat[i], leviers[i] = ajustement_local_avec_levier(x_i, xs, D, E, p, lam)
            mu_hat = E * phi_hat
            deviance_tot = float(np.sum(deviance_poisson(D, mu_hat)))
            df_effectifs = float(np.sum(leviers))
            aic = critere_aic(deviance_tot, df_effectifs)
            resultats.append({
                "p": p, "lambda": lam, "AIC": aic,
                "degres_liberte": df_effectifs, "deviance": deviance_tot,
                "phi_hat": phi_hat,
            })

    if not resultats:
        raise ValueError("Aucun couple (p, lambda) candidat n'est valide (lambda >= p+2 requis).")

    meilleur = min(resultats, key=lambda r: r["AIC"])
    return meilleur, resultats


def deviance_poisson(D, mu):
    """Déviance d'un modèle de Poisson (utilisée pour l'AIC, spec étape 9d /
    étape 11d) :

        Déviance = 2*( D*ln(D/mu) - (D - mu) )   (convention 0*ln(0)=0 si D=0)
    """
    D = np.asarray(D, dtype=float)
    mu = np.asarray(mu, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        terme_log = np.where(D > 0, D * np.log(D / mu), 0.0)
    return 2.0 * (terme_log - (D - mu))


def critere_aic(deviance_totale: float, degres_liberte_effectifs: float) -> float:
    """Critère AIC (spec étape 9d) :

        AIC = Σ Déviance + 2*ν

    # HYPOTHÈSE: la spec (zone d'ombre Z6) indique une incohérence entre le
    # texte du mémoire ("ν est le plus haut degré du polynôme") et les valeurs
    # numériques rapportées (degrés de liberté non entiers, ex : 9,39). On
    # retient ici la convention standard des lissages non paramétriques :
    # ν = degrés de liberté EFFECTIFS du lissage (trace de la matrice de
    # lissage / hat-matrix), définition usuelle de l'AIC pour un lisseur local
    # (Loess / Cleveland-Devlin) et cohérente avec les valeurs non entières
    # rapportées dans le mémoire.
    """
    return deviance_totale + 2.0 * degres_liberte_effectifs


def appliquer_derives_reference(phi_x_t0, phi_ref_t0, phi_ref_t):
    """Projection de la table du moment par application des dérives des forces
    de mortalité de la référence (spec étape 9e) :

        ratio_ref_x(t) = phi_ref_x(t+1) / phi_ref_x(t)
        phî_x(t+1) = phî_x(t) * ratio_ref_x(t)

    # HYPOTHÈSE: la spec (zone d'ombre Z7) indique que le mémoire ne formalise
    # pas explicitement la formule d'application itérative des dérives ("nous
    # appliquons les dérives calculées sur la table de référence
    # φ_x(t+1)/φ_x(t)"). On retient l'interprétation multiplicative directe la
    # plus simple, qui reproduit exactement la référence si la table du moment
    # coïncide avec elle en t0 (propriété testée en T8).

    phi_x_t0 : forces de mortalité de la table du moment ajustée en année de
        base t0 (vecteur par âge).
    phi_ref_t0 : forces de mortalité de la référence en t0 (même vecteur
        d'âges).
    phi_ref_t : forces de mortalité de la référence à l'année cible t (même
        vecteur d'âges).
    """
    phi_x_t0 = np.asarray(phi_x_t0, dtype=float)
    phi_ref_t0 = np.asarray(phi_ref_t0, dtype=float)
    phi_ref_t = np.asarray(phi_ref_t, dtype=float)
    ratio = phi_ref_t / phi_ref_t0
    return phi_x_t0 * ratio


def projeter_table_moment(phi_x_t0, phi_ref: dict, t0: int, t_max: int) -> dict:
    """Applique la projection année après année (spec étape 9e), t = t0+1,
    ..., t_max.

    phi_ref : dict {annee: array des forces de mortalité de référence par
        âge}.
    Retourne dict {annee: array phi_x(t)} pour t = t0, ..., t_max.
    """
    resultat = {t0: np.asarray(phi_x_t0, dtype=float)}
    for t in range(t0 + 1, t_max + 1):
        resultat[t] = appliquer_derives_reference(resultat[t - 1], phi_ref[t - 1], phi_ref[t])
    return resultat
