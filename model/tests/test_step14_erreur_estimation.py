"""Tests T13, T14 — Erreur d'estimation Monte-Carlo (spec_model.md, étape 14 /
section 7)."""
import numpy as np
import pytest

from model.step14_erreur_estimation import (
    coefficient_variation,
    intervalle_confiance_taux,
    esperance_vie_generationnelle_partielle_simulee,
    bornes_confiance_ev,
)


def test_valeurs_possibles_petit_effectif():
    # q=0.3, n=2 : les seules valeurs possibles de q̂ sont {0, 0.5, 1}
    # avec probabilités {0.49, 0.42, 0.09} (énumération exhaustive, spec T13).
    q = 0.3
    proba_0 = (1 - q) ** 2
    proba_05 = 2 * q * (1 - q)
    proba_1 = q ** 2
    assert proba_0 == pytest.approx(0.49, abs=1e-9)
    assert proba_05 == pytest.approx(0.42, abs=1e-9)
    assert proba_1 == pytest.approx(0.09, abs=1e-9)
    assert proba_0 + proba_05 + proba_1 == pytest.approx(1.0)


def test_loi_des_grands_nombres_cv():
    rng = np.random.default_rng(123)
    q = 0.1
    n = 10_000
    K = 2_000
    tirages = rng.binomial(n, q, size=K) / n
    cv = coefficient_variation(tirages)
    cv_theorique = np.sqrt(q * (1 - q) / n) / q
    assert cv_theorique == pytest.approx(0.03, abs=0.003)
    assert cv == pytest.approx(cv_theorique, rel=0.15)


def test_couverture_empirique_intervalle_confiance():
    rng = np.random.default_rng(7)
    q_vrai = 0.05
    n = 500
    K = 5000
    u = 1.96
    tirages = rng.binomial(n, q_vrai, size=K) / n
    couverts = 0
    for q_hat in tirages:
        borne_inf, borne_sup = intervalle_confiance_taux(q_hat, n, u)
        if borne_inf <= q_vrai <= borne_sup:
            couverts += 1
    taux_couverture = couverts / K
    assert taux_couverture == pytest.approx(0.95, abs=0.03)


def test_ev_bandes_degenerees_sans_bruit():
    K, n = 100, 5
    q_constant = np.full((K, n), 0.5)
    ev = esperance_vie_generationnelle_partielle_simulee(q_constant)
    assert np.allclose(ev, ev[0])
    borne_inf, borne_sup = bornes_confiance_ev(ev, alpha=0.05)
    assert borne_inf == pytest.approx(borne_sup, abs=1e-9)


def test_ev_monotonie_en_q():
    K, n = 500, 10
    rng = np.random.default_rng(99)
    q_a = np.clip(rng.normal(0.05, 0.005, size=(K, n)), 0.001, 0.5)
    q_b = np.clip(rng.normal(0.15, 0.005, size=(K, n)), 0.001, 0.5)
    ev_a = esperance_vie_generationnelle_partielle_simulee(q_a)
    ev_b = esperance_vie_generationnelle_partielle_simulee(q_b)
    assert np.mean(ev_a) > np.mean(ev_b)
