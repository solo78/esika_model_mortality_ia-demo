"""
Étape 14 — Mesure de l'erreur d'estimation (fluctuations d'échantillonnage,
Monte-Carlo).

Référence : specifications/spec_model.md, section 4, "Étape 14".
Tests unitaires associés : section 7, T13 (Monte-Carlo taux bruts) et T14
(EV générationnelle partielle et bornes).
"""
from __future__ import annotations

import numpy as np

from model.common import logit, expit


# --- 14a. Risque sur les taux bruts ---

def simuler_taux_bruts(q: float, n_expose: int, K: int,
                        rng: np.random.Generator | None = None) -> np.ndarray:
    """Simulation de Monte-Carlo des taux bruts (spec étape 14a) :

        D_{x,t} = Σ Y_i,   Y_i ~ Bernoulli(q) i.i.d.
        q̂^k = (1/n) Σ Y_i     pour k = 1, ..., K
    """
    if rng is None:
        rng = np.random.default_rng()
    tirages = rng.binomial(n_expose, q, size=K)
    return tirages / n_expose


def coefficient_variation(q_simules) -> float:
    """Coefficient de variation des taux simulés (spec étape 14a) :

        cv = sqrt( (1/(K-1)) * Σ_k (q^k - mean(q^k))² ) / mean(q^k)
    """
    q_simules = np.asarray(q_simules, dtype=float)
    K = len(q_simules)
    moyenne = np.mean(q_simules)
    ecart_type = np.sqrt(np.sum((q_simules - moyenne) ** 2) / (K - 1))
    return float(ecart_type / moyenne)


def intervalle_confiance_taux(q_hat: float, n: float, u_alpha_sur_2: float) -> tuple[float, float]:
    """Intervalle de confiance ponctuel sur q (spec étape 14a) :

        q ∈ q̂ ± u_{α/2} * sqrt( q̂*(1-q̂) / n )
    """
    demi_largeur = u_alpha_sur_2 * np.sqrt(q_hat * (1.0 - q_hat) / n)
    return float(q_hat - demi_largeur), float(q_hat + demi_largeur)


def esperance_vie_generationnelle_partielle_simulee(q_simules_diag) -> np.ndarray:
    """EV^k_{xt(x:x+n)} pour chaque simulation k (spec étape 14a) :

        EV^k = Σ_{h=1}^{n} Π_{u=0}^{h-1} (1 - q^k_{x+u,t+u})

    q_simules_diag : tableau (K, n) des q^k_{x+u,t+u} simulés, une ligne par
    simulation k, une colonne par décalage u = 0, ..., n-1.
    """
    q_simules_diag = np.asarray(q_simules_diag, dtype=float)
    survie_cumulee = np.cumprod(1.0 - q_simules_diag, axis=1)
    return np.sum(survie_cumulee, axis=1)


def bornes_confiance_ev(ev_simulees, alpha: float = 0.05) -> tuple[float, float]:
    """Bornes de l'intervalle de confiance sur l'espérance de vie
    générationnelle partielle, par quantiles empiriques des K simulations
    (spec étape 14a) :

        EV^i = quantile(alpha/2)      EV^s = quantile(1 - alpha/2)
    """
    ev_simulees = np.asarray(ev_simulees, dtype=float)
    borne_inf = float(np.quantile(ev_simulees, alpha / 2.0))
    borne_sup = float(np.quantile(ev_simulees, 1.0 - alpha / 2.0))
    return borne_inf, borne_sup


# --- 14b. Risque sur les paramètres (méthode Logit) ---

def simuler_parametres_logit(q_ref, n_expose, a_vrai: float, b_vrai: float, K: int,
                               rng: np.random.Generator | None = None) -> np.ndarray:
    """Simule K jeux de taux bruts sous le modèle Logit vrai (a_vrai, b_vrai),
    puis ré-estime (a^k, b^k) par régression sur les logits simulés (spec
    étape 14b).

    Retourne un tableau (K, 2) des couples (a^k, b^k).
    """
    if rng is None:
        rng = np.random.default_rng()
    q_ref = np.asarray(q_ref, dtype=float)
    n_expose = np.asarray(n_expose, dtype=float)
    z = logit(q_ref)
    q_vrai = expit(a_vrai * z + b_vrai)

    resultats = np.empty((K, 2))
    for k in range(K):
        tirages = rng.binomial(n_expose.astype(int), q_vrai) / n_expose
        tirages = np.clip(tirages, 1e-6, 1 - 1e-6)  # éviter logit(0) ou logit(1)
        y_k = logit(tirages)
        z_bar, y_bar = np.mean(z), np.mean(y_k)
        a_k = np.sum((z - z_bar) * (y_k - y_bar)) / np.sum((z - z_bar) ** 2)
        b_k = y_bar - a_k * z_bar
        resultats[k] = [a_k, b_k]
    return resultats


def coefficient_dispersion(q_simules, q_theta_hat) -> np.ndarray:
    """Coefficient de dispersion des taux ajustés autour des taux estimés par
    le modèle central (spec étape 14b) :

        omega_x = sqrt( E[(q^k_x(theta^k) - q_x(theta_hat))²] )
        c(omega_x) = omega_x / q_x(theta_hat)

    q_simules : tableau (K, n_ages) des q_x(theta^k) simulés.
    q_theta_hat : tableau (n_ages,) des q_x(theta_hat) centraux.
    """
    q_simules = np.asarray(q_simules, dtype=float)
    q_theta_hat = np.asarray(q_theta_hat, dtype=float)
    omega = np.sqrt(np.mean((q_simules - q_theta_hat) ** 2, axis=0))
    return omega / q_theta_hat
