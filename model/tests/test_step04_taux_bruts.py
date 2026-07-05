"""Test T2 — Taux brut de Hoem (spec_model.md, étape 4 / section 7)."""
import numpy as np
import pytest

from model.step04_taux_bruts import taux_brut_hoem, variance_taux_brut


def test_taux_brut_hoem_valeur_connue():
    q = taux_brut_hoem(D=5, E=200)
    assert q == pytest.approx(0.025)


def test_variance_taux_brut_valeur_connue():
    q = taux_brut_hoem(D=5, E=200)
    var = variance_taux_brut(q, L=200)
    assert var == pytest.approx(0.025 * 0.975 / 200, abs=1e-9)
    assert var == pytest.approx(1.21875e-4, abs=1e-9)


def test_exposition_nulle_renvoie_nan():
    q = taux_brut_hoem(D=5, E=0)
    assert np.isnan(q)
