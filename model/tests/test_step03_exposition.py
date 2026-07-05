"""Test T1 — Exposition actuarielle (spec_model.md, étape 3 / section 7)."""
import pytest

from model.step03_exposition import exposition_actuarielle, exposition_actuarielle_forme_tr_c


def test_exposition_actuarielle_valeur_connue():
    # Input : n_x^t = 100, d_x^t = 10, c_x^t = 4, tr_x^t = 8.
    n_t = 100
    d_t = 10
    c_t = 4
    tr_t = 8
    n_t1 = n_t - d_t - c_t + tr_t  # relation de chaînage (étape 2) => 94
    assert n_t1 == 94

    exp_formule_1 = exposition_actuarielle(n_t, n_t1, d_t)
    assert exp_formule_1 == pytest.approx(102.0)

    tr_moins_c = tr_t - c_t  # = 4
    exp_formule_2 = exposition_actuarielle_forme_tr_c(n_t, tr_moins_c)
    assert exp_formule_2 == pytest.approx(102.0)

    # Les deux écritures de l'estimateur actuariel sont équivalentes.
    assert exp_formule_1 == pytest.approx(exp_formule_2)
