"""Test T5 — SMR (spec_model.md, étape 7 / section 7)."""
import numpy as np
import pytest

from model.step07_smr import calculer_smr, table_smr


def test_smr_valeur_connue():
    L = np.array([1000.0, 1000.0])
    q_ref = np.array([0.01, 0.02])
    D = np.array([15.0, 30.0])

    smr = calculer_smr(D, L, q_ref)

    deces_attendus = 1000 * (-np.log(0.99)) + 1000 * (-np.log(0.98))
    assert deces_attendus == pytest.approx(30.2530, abs=1e-3)

    assert smr == pytest.approx(45.0 / deces_attendus, abs=1e-6)
    assert smr == pytest.approx(1.4875, abs=1e-3)

    table = table_smr(smr, q_ref)
    np.testing.assert_allclose(table, smr * q_ref, atol=1e-12)
    assert table[0] == pytest.approx(0.014875, abs=1e-5)
    assert table[1] == pytest.approx(0.029750, abs=1e-5)


def test_smr_egal_1_si_deces_conformes_a_la_reference():
    L = np.array([500.0, 800.0, 300.0])
    q_ref = np.array([0.01, 0.03, 0.05])
    phi_ref = -np.log(1 - q_ref)
    D = L * phi_ref  # D_x = -L*ln(1-q_ref_x) exactement (propriété spec T5)

    smr = calculer_smr(D, L, q_ref)
    assert smr == pytest.approx(1.0, abs=1e-9)
