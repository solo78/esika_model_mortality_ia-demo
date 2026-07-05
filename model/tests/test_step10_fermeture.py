"""Test T9 — Fermeture Denuit-Goderniaux (spec_model.md, étape 10 / section 7)."""
import numpy as np
import pytest

from model.step10_fermeture import fermeture_denuit_goderniaux


def test_borne_x_max_egale_1():
    q_hat = fermeture_denuit_goderniaux(q_85=0.10, x=np.array([130.0]))
    assert q_hat[0] == pytest.approx(1.0, abs=1e-12)


def test_continuite_en_85():
    q_hat = fermeture_denuit_goderniaux(q_85=0.10, x=np.array([85.0]))
    assert q_hat[0] == pytest.approx(0.10, abs=1e-12)


def test_valeur_intermediaire():
    q_hat = fermeture_denuit_goderniaux(q_85=0.10, x=np.array([107.5]))
    # ((130-107.5)/45)^2 = 0.25 => q = 0.10^0.25
    assert q_hat[0] == pytest.approx(0.10 ** 0.25, abs=1e-6)
    assert q_hat[0] == pytest.approx(0.5623, abs=1e-4)


def test_croissance_strictement_monotone():
    x = np.linspace(85.0, 130.0, 100)
    q_hat = fermeture_denuit_goderniaux(q_85=0.10, x=x)
    assert np.all(np.diff(q_hat) > 0)
