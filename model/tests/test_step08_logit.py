"""Test T6 — Logit (spec_model.md, étape 8 / section 7)."""
import numpy as np
import pytest

from model.common import logit, expit
from model.step08_logit import estimer_parametres_logit, table_logit


def test_estimation_logit_sans_bruit_retrouve_alpha_beta():
    x = np.arange(40, 86, dtype=float)
    q_ref = expit(-9.0 + 0.08 * x)
    alpha_vrai, beta_vrai = 0.95, 0.10
    q_obs = expit(alpha_vrai * logit(q_ref) + beta_vrai)
    expositions = np.full_like(x, 1000.0)

    alpha_hat, beta_hat = estimer_parametres_logit(q_obs, q_ref, poids=expositions)

    assert alpha_hat == pytest.approx(alpha_vrai, abs=1e-8)
    assert beta_hat == pytest.approx(beta_vrai, abs=1e-8)

    q_reconstruit = table_logit(alpha_hat, beta_hat, q_ref)
    np.testing.assert_allclose(q_reconstruit, q_obs, atol=1e-10)


def test_inegalite_de_jensen_sous_estimation_pour_q_faible():
    # Propriété de Jensen (spec étape 8, test T6) : avec bruit binomial simulé
    # et q < 0.5, mean(logit(q̂_sim)) <= logit(q_vrai) en espérance (logit est
    # concave sur ]0 ; 0.5[).
    rng = np.random.default_rng(42)
    x = np.arange(40, 70, dtype=float)  # âges avec q faible (< 0.5)
    q_ref = expit(-9.0 + 0.08 * x)
    assert np.all(q_ref < 0.5)

    n_simulations = 2000
    n_expose = 5000
    logits_simules = []
    for age_idx in range(len(x)):
        q_vrai = q_ref[age_idx]
        tirages = rng.binomial(n_expose, q_vrai, size=n_simulations) / n_expose
        tirages = np.clip(tirages, 1e-6, 1 - 1e-6)
        logits_simules.append(np.mean(logit(tirages)))
    logits_simules = np.array(logits_simules)

    logit_vrai = logit(q_ref)
    assert np.mean(logits_simules) <= np.mean(logit_vrai) + 1e-3
