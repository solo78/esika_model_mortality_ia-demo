"""Test T3 — Conversions q <-> phi (spec_model.md, hypothèse H1 / section 7)."""
import numpy as np
import pytest

from model.common import q_to_phi, phi_to_q


def test_q_to_phi_valeur_connue():
    q = 0.01
    phi = q_to_phi(q)
    assert phi == pytest.approx(-np.log(0.99), abs=1e-12)
    assert phi == pytest.approx(0.0100503, abs=1e-6)


def test_aller_retour_q_phi():
    q = 0.01
    phi = q_to_phi(q)
    q_retour = phi_to_q(phi)
    assert q_retour == pytest.approx(q, abs=1e-12)


def test_cas_limite_q_egal_1():
    # q = 1 => phi = +inf ; géré par la fermeture (q_130 = 1), pas d'exception.
    phi = q_to_phi(1.0)
    assert np.isinf(phi)
