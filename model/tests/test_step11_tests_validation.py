"""Tests T10, T11 — Tests statistiques et indicateurs de la table de survie
(spec_model.md, étape 11 / section 7)."""
import numpy as np
import pytest

from model.step11_tests_validation import (
    calculer_test_signes,
    calculer_test_runs,
    deviance_totale,
    statistique_chi2_ajustement,
    r_carre,
    mape,
    survivants_generationnels,
    esperance_vie_generationnelle,
    esperance_vie_generationnelle_partielle,
    age_median_deces,
)


def test_signes_valeur_connue():
    # n+ = 30, n- = 20 => xi = (|30-20|-1)/sqrt(50) ~= 1.2728
    q_hat = np.concatenate([np.ones(30), np.zeros(20)])  # q_hat > q_obs => 30 signes +
    q_obs = np.concatenate([np.zeros(30), np.ones(20)])  # q_hat < q_obs => 20 signes -
    resultat = calculer_test_signes(q_hat, q_obs)
    assert resultat["n_plus"] == 30
    assert resultat["n_moins"] == 20
    assert resultat["xi"] == pytest.approx(1.2728, abs=1e-3)
    assert resultat["H0_acceptee"] is True
    assert resultat["p_valeur"] == pytest.approx(0.2031, abs=1e-2)


def test_runs_sequence_alternee():
    # séquence [+,+,-,-,+,-] => n+ = 3, n- = 3, runs = 4
    signes = np.array([1, 1, -1, -1, 1, -1])
    resultat = calculer_test_runs(signes)
    assert resultat["nb_runs"] == 4
    assert resultat["mu"] == pytest.approx(4.0, abs=1e-9)
    assert resultat["sigma"] == pytest.approx(np.sqrt(1.2), abs=1e-9)
    assert resultat["xi"] == pytest.approx(0.0, abs=1e-9)


def test_deviance_nulle_si_ajustement_parfait():
    D = np.array([10.0])
    E = np.array([1.0])
    phi_hat = np.array([10.0])  # E*phi_hat = 10 = D
    assert deviance_totale(D, E, phi_hat) == pytest.approx(0.0, abs=1e-12)


def test_deviance_valeur_connue():
    D = np.array([12.0])
    E = np.array([1.0])
    phi_hat = np.array([10.0])
    attendu = 2 * (12 * np.log(1.2) - 2)
    assert deviance_totale(D, E, phi_hat) == pytest.approx(attendu, abs=1e-9)


def test_chi2_cellule_valeur_connue():
    D = np.array([12.0])
    E = np.array([1000.0])
    phi_hat = np.array([0.01])  # E*phi_hat = 10
    attendu = (2.0) ** 2 / (10.0 * 0.99)
    assert statistique_chi2_ajustement(D, E, phi_hat) == pytest.approx(attendu, abs=1e-9)
    assert statistique_chi2_ajustement(D, E, phi_hat) == pytest.approx(0.4040, abs=1e-3)


def test_r2_et_mape_parfaits_si_ajustement_exact():
    D = np.array([5.0, 20.0, 50.0])
    E = np.array([1000.0, 1000.0, 1000.0])
    phi_hat = D / E  # ajustement exact
    assert r_carre(D, E, phi_hat) == pytest.approx(1.0, abs=1e-9)
    assert mape(D, E, phi_hat) == pytest.approx(0.0, abs=1e-9)


def test_table_survie_q_constant():
    # q = 0.5 constant, l0 = 8 : l = [8, 4, 2, 1, ...]
    q_diag = np.full(40, 0.5)  # assez de termes pour que la queue soit négligeable
    l = survivants_generationnels(q_diag, racine=8.0)
    np.testing.assert_allclose(l[:4], [8.0, 4.0, 2.0, 1.0], atol=1e-9)

    e0 = esperance_vie_generationnelle(l)
    assert e0 == pytest.approx(1.0, abs=1e-6)


def test_ev_partielle_q_constant():
    q_diag = np.full(2, 0.5)
    ev = esperance_vie_generationnelle_partielle(q_diag)
    assert ev == pytest.approx(0.75, abs=1e-9)


def test_age_median_q_constant():
    q_diag = np.full(10, 0.5)
    l = survivants_generationnels(q_diag, racine=8.0)
    age_median = age_median_deces(l)
    assert age_median == pytest.approx(1.0, abs=1e-6)
