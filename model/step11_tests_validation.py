"""
Étape 11 — Tests de validation et sélection de la méthode.

Référence : specifications/spec_model.md, section 4, "Étape 11".
Tests unitaires associés : section 7, T10 (tests statistiques) et T11
(indicateurs de la table de survie).
"""
from __future__ import annotations

import numpy as np
from scipy.stats import norm


# --- 11a. Résidus ---

def residu_reponse(q_obs, q_hat):
    """r_{x,t} = q_x(t) - q̂_x(t) (spec étape 11a)."""
    return np.asarray(q_obs, dtype=float) - np.asarray(q_hat, dtype=float)


def residu_pearson(D, L, q_hat, variance_L_qhat):
    """r_{x,t} = (D_{x,t} - L_{x,t}*q̂_x(t)) / sqrt(var[L_{x,t}*q̂_x(t)])
    (spec étape 11a).

    variance_L_qhat : var[L*q̂] fournie explicitement (par ex. L*q̂*(1-q̂) sous
    hypothèse binomiale) ; la spec ne précise pas la formule de cette variance.
    """
    D = np.asarray(D, dtype=float)
    L = np.asarray(L, dtype=float)
    q_hat = np.asarray(q_hat, dtype=float)
    variance_L_qhat = np.asarray(variance_L_qhat, dtype=float)
    return (D - L * q_hat) / np.sqrt(variance_L_qhat)


def residu_deviance(D, L, q_hat, deviance):
    """r_{x,t} = signe(D_{x,t} - L_{x,t}*q̂_x(t)) * sqrt(Déviance_{x,t})
    (spec étape 11a)."""
    D = np.asarray(D, dtype=float)
    L = np.asarray(L, dtype=float)
    q_hat = np.asarray(q_hat, dtype=float)
    deviance = np.asarray(deviance, dtype=float)
    signe = np.sign(D - L * q_hat)
    return signe * np.sqrt(np.clip(deviance, 0, None))


# --- 11d. Quantités globales d'ajustement ---

def statistique_chi2_ajustement(D, E, phi_hat) -> float:
    """chi2 = Σ (D - E*phi_hat)² / (E*phi_hat*(1-phi_hat)) (spec étape 11d)."""
    D = np.asarray(D, dtype=float)
    E = np.asarray(E, dtype=float)
    phi_hat = np.asarray(phi_hat, dtype=float)
    denom = E * phi_hat * (1.0 - phi_hat)
    with np.errstate(divide="ignore", invalid="ignore"):
        termes = np.where(denom > 0, (D - E * phi_hat) ** 2 / denom, 0.0)
    return float(np.sum(termes))


def r_carre(D, E, phi_hat) -> float:
    """R² = 1 - Σ(D/E - phi_hat)² / Σ(D/E - mean(D/E))² (spec étape 11d, forme
    standard retenue, cf. spec zone d'ombre Z10)."""
    D = np.asarray(D, dtype=float)
    E = np.asarray(E, dtype=float)
    phi_hat = np.asarray(phi_hat, dtype=float)
    taux_observe = D / E
    residus = taux_observe - phi_hat
    moyenne = np.mean(taux_observe)
    sst = np.sum((taux_observe - moyenne) ** 2)
    sse = np.sum(residus ** 2)
    if sst == 0:
        return 1.0 if sse == 0 else 0.0
    return float(1.0 - sse / sst)


def mape(D, E, phi_hat) -> float:
    """MAPE = 100 * Σ|(D/E - phi_hat)/(D/E)| / Σ D (spec étape 11d).
    Critère : plus faible = meilleur ajustement (cf. spec zone d'ombre Z17)."""
    D = np.asarray(D, dtype=float)
    E = np.asarray(E, dtype=float)
    phi_hat = np.asarray(phi_hat, dtype=float)
    taux_observe = D / E
    with np.errstate(divide="ignore", invalid="ignore"):
        termes = np.where(taux_observe != 0,
                           np.abs((taux_observe - phi_hat) / taux_observe), 0.0)
    return float(100.0 * np.sum(termes) / np.sum(D))


def deviance_totale(D, E, phi_hat) -> float:
    """Déviance totale (modèle de Poisson, spec étape 11d) :

        Déviance_{x,t} = 2*( D*ln(D/(E*phi_hat)) - (D - E*phi_hat) )
        Déviance totale = Σ Déviance_{x,t}
    """
    D = np.asarray(D, dtype=float)
    E = np.asarray(E, dtype=float)
    phi_hat = np.asarray(phi_hat, dtype=float)
    mu = E * phi_hat
    with np.errstate(divide="ignore", invalid="ignore"):
        terme_log = np.where(D > 0, D * np.log(D / mu), 0.0)
    return float(np.sum(2.0 * (terme_log - (D - mu))))


# --- 11c / 11e / 11f. Tests statistiques ---

def calculer_test_smr_byar(D: float, E: float) -> dict:
    """Test du SMR global (H0 : SMR=1), forme standard de Byar (spec
    étape 11c).

    # HYPOTHÈSE: la statistique imprimée dans le mémoire
    # (xi^SMR = 9*(1-1/9-(D/E)^(1/3))^2) n'est ni centrée ni de variance 1 ;
    # cf. spec zone d'ombre Z9. On retient la forme standard de Byar
    # (Liddell, 1960), plus conservatrice et usuelle pour ce test :
    #
    #   xi = 3*sqrt(D)*(1 - 1/(9D) - (D/E)^(1/3))  ~ N(0,1) sous H0
    """
    smr = D / E
    xi = 3.0 * np.sqrt(D) * (1.0 - 1.0 / (9.0 * D) - smr ** (1.0 / 3.0))
    p_valeur = 2.0 * (1.0 - norm.cdf(abs(xi)))
    return {"SMR": smr, "xi": float(xi), "p_valeur": float(p_valeur),
            "H0_acceptee": bool(abs(xi) <= 1.96)}


def calculer_test_signes(q_hat, q_obs) -> dict:
    """Test des signes (Forfar et al., spec étape 11e).

        sign_{x,t} = signe(q̂_{x,t} - q_{x,t})
        xi^SIG = (|n+ - n-| - 1) / sqrt(n)     ~ N(0,1) sous H0
    """
    q_hat = np.asarray(q_hat, dtype=float)
    q_obs = np.asarray(q_obs, dtype=float)
    signes = np.sign(q_hat - q_obs)
    n_plus = int(np.sum(signes > 0))
    n_moins = int(np.sum(signes < 0))
    n = n_plus + n_moins
    xi = (abs(n_plus - n_moins) - 1) / np.sqrt(n)
    p_valeur = 2.0 * (1.0 - norm.cdf(abs(xi)))
    return {
        "n_plus": n_plus, "n_moins": n_moins, "xi": float(xi),
        "p_valeur": float(p_valeur), "H0_acceptee": bool(abs(xi) <= 1.96),
    }


def calculer_test_runs(signes) -> dict:
    """Test des runs (Debón et al., spec étape 11f). signes : tableau de
    signes (+1/-1) déjà calculé (ex : sortie de test_des_signes).

        mu = 2*n+*n- / (n++n-) + 1
        sigma² = 2*n+*n-*(2*n+*n- - n+ - n-) / ((n++n-)²*(n++n- -1))
        xi^RUN = (nb_runs - mu) / sigma     ~ N(0,1) sous H0

    # HYPOTHÈSE: la spec (zone d'ombre Z11) indique que le mémoire écrit
    # mu = 2n+n-/(n++n-) - 1 ; on retient la forme standard de Wald-Wolfowitz
    # (mu = ... + 1), plus conservatrice et usuelle pour ce test.
    """
    signes = np.asarray(signes)
    n_plus = int(np.sum(signes > 0))
    n_moins = int(np.sum(signes < 0))
    n = n_plus + n_moins

    nb_runs = 1
    for i in range(1, len(signes)):
        if signes[i] != signes[i - 1]:
            nb_runs += 1

    mu = 2.0 * n_plus * n_moins / n + 1.0
    sigma2 = (2.0 * n_plus * n_moins * (2 * n_plus * n_moins - n)) / (n ** 2 * (n - 1))
    sigma = np.sqrt(sigma2)
    xi = (nb_runs - mu) / sigma
    p_valeur = 2.0 * (1.0 - norm.cdf(abs(xi)))
    return {
        "nb_runs": nb_runs, "mu": float(mu), "sigma": float(sigma), "xi": float(xi),
        "p_valeur": float(p_valeur), "H0_acceptee": bool(abs(xi) <= 1.96),
    }


# --- 11g. Cohérence des tendances : table de survie et indicateurs ---

def survivants_generationnels(q_diag, racine: float = 100000.0) -> np.ndarray:
    """Construit l_{x+k,t+k} le long d'une diagonale générationnelle (spec
    étape 11g) :

        l_{x+1,t+1} = l_{x,t} * (1 - q̂_x(t))     avec l_{x0,.} = racine

    q_diag : tableau des q_{x0+k, t0+k} pour k = 0, 1, 2, ... (une génération).
    Retourne l : tableau de taille len(q_diag)+1 (l[0] = racine, l[k] =
    survivants après k transitions).
    """
    q_diag = np.asarray(q_diag, dtype=float)
    l = np.empty(len(q_diag) + 1)
    l[0] = racine
    for k in range(len(q_diag)):
        l[k + 1] = l[k] * (1.0 - q_diag[k])
    return l


def esperance_vie_generationnelle(l) -> float:
    """e_{x,t} = Σ_{k=1}^{+inf} l_{x+k,t+k} / l_{x,t} (spec étape 11g).

    l : tableau des survivants l[0]=l_{x,t}, l[1]=l_{x+1,t+1}, ... (troncature
    à la taille du tableau fourni).
    """
    l = np.asarray(l, dtype=float)
    return float(np.sum(l[1:]) / l[0])


def age_median_deces(l) -> float:
    """Âge médian au décès : plus petit k tel que l_k <= l_0/2 (spec étape
    11g), par interpolation linéaire entre k-1 et k."""
    l = np.asarray(l, dtype=float)
    seuil = l[0] / 2.0
    indices = np.where(l <= seuil)[0]
    if len(indices) == 0:
        return float(len(l) - 1)
    k = indices[0]
    if k == 0:
        return 0.0
    l_avant, l_apres = l[k - 1], l[k]
    fraction = (l_avant - seuil) / (l_avant - l_apres) if l_avant != l_apres else 0.0
    return float((k - 1) + fraction)


def entropie(l) -> float:
    """Entropie (spec étape 11g) :

        H_{x,t} = -Σ_{k>=1} l_{x+k,t+k}*ln(l_{x+k,t+k}) / Σ_{k>=1} l_{x+k,t+k}

    # HYPOTHÈSE: la spec (zone d'ombre Z12) indique que la formule imprimée
    # dans le mémoire omet le ln. On retient la forme standard de l'entropie
    # de Keyfitz (avec ln), cohérente avec l'interprétation "gain relatif
    # d'espérance de vie" donnée dans le texte du mémoire.
    """
    l = np.asarray(l[1:], dtype=float)
    l = l[l > 0]
    return float(-np.sum(l * np.log(l)) / np.sum(l))


def esperance_vie_generationnelle_partielle(q_diag) -> float:
    """EV_{x,t(x:x+n)} = Σ_{h=1}^{n} Π_{u=0}^{h-1} (1 - q_{x+u,t+u})
    (spec étape 11g / 14a).

    q_diag : tableau des q_{x+u,t+u} pour u = 0, ..., n-1.
    """
    q_diag = np.asarray(q_diag, dtype=float)
    survie_cumulee = np.cumprod(1.0 - q_diag)
    return float(np.sum(survie_cumulee))
