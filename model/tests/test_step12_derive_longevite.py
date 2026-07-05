"""Test T12 — Coefficients d'amélioration (spec_model.md, étape 12 / section 7)."""
import pytest

from model.step12_derive_longevite import coefficient_amelioration


def test_derive_negative_valeur_connue():
    derive = coefficient_amelioration(q_x_t=0.020, q_x_t1=0.019)
    assert derive == pytest.approx(-0.05263, abs=1e-5)
    assert derive < 0
