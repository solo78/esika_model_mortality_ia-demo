"""Tests T7, T8 — Méthode Dérive : Loess Poisson et application des dérives
(spec_model.md, étape 9 / section 7)."""
import numpy as np
import pytest

from model.step09_derive import (
    ajustement_local_loess_poisson,
    poids_epanechnikov,
    taux_central_mortalite,
    appliquer_derives_reference,
    projeter_table_moment,
)


def test_taux_central_sans_lissage():
    phi = taux_central_mortalite(D_x=12, E_x=400)
    assert phi == pytest.approx(0.03)


def test_polynome_exact_reproduit_quel_que_soit_lambda():
    x = np.arange(40, 90, dtype=float)  # 50 âges
    a, b, c = -3.0, 0.02, 0.0007
    ln_mu_vrai = a + b * x + c * x ** 2
    E = np.full_like(x, 1000.0)
    D = E * np.exp(ln_mu_vrai)  # aucune donnée bruitée : le modèle est exact

    x_i = 65.0
    idx_i = np.where(x == x_i)[0][0]
    phi_vrai = np.exp(ln_mu_vrai[idx_i])

    for lam in (11, 21, 33, 49):
        _, phi_hat = ajustement_local_loess_poisson(x_i, x, D, E, p=2, lam=lam)
        assert phi_hat == pytest.approx(phi_vrai, rel=1e-6)


def test_poids_epanechnikov_nullite_hors_fenetre():
    # lambda=5 => h=2 ; pour x_j - x_i = 0, 1, 2, 3 => w = 0.75*[1, 0.75, 0, 0]
    ecarts = np.array([0.0, 1.0, 2.0, 3.0])
    h = 2.0
    w = poids_epanechnikov(ecarts / h)
    attendu = np.array([0.75 * 1.0, 0.75 * 0.75, 0.0, 0.0])
    np.testing.assert_allclose(w, attendu, atol=1e-12)


def test_application_derives_valeur_connue():
    # phi_x(2007) = 0.02 ; phi_ref_x(t) = 0.03 * 0.98^(t-2007)
    phi_x_2007 = np.array([0.02])
    phi_ref_2007 = np.array([0.03])
    phi_ref_2010 = np.array([0.03 * 0.98 ** 3])

    phi_2010 = appliquer_derives_reference(phi_x_2007, phi_ref_2007, phi_ref_2010)
    assert phi_2010[0] == pytest.approx(0.02 * 0.98 ** 3, abs=1e-9)
    assert phi_2010[0] == pytest.approx(0.018824, abs=1e-6)


def test_projection_reproduit_reference_si_coincidence_en_t0():
    annees = range(2007, 2015)
    phi_ref = {t: np.array([0.03 * 0.98 ** (t - 2007), 0.05 * 0.97 ** (t - 2007)])
               for t in annees}
    phi_x_t0 = phi_ref[2007].copy()

    projection = projeter_table_moment(phi_x_t0, phi_ref, t0=2007, t_max=2014)

    for t in annees:
        np.testing.assert_allclose(projection[t], phi_ref[t], atol=1e-12)
