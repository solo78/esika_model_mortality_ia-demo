"""Test T4 — Lissage Whittaker-Henderson (spec_model.md, étape 5 / section 7)."""
import numpy as np
import pytest

from model.step05_whittaker_henderson import whittaker_henderson_1d


def test_h_tend_vers_zero_fidelite_pure():
    q_brut = np.array([0.01, 0.05, 0.20, 0.02, 0.15])
    poids = np.array([0.3, 0.2, 0.1, 0.25, 0.15])
    q_lisse = whittaker_henderson_1d(q_brut, poids, h=1e-10, z=1)
    assert np.max(np.abs(q_lisse - q_brut)) < 1e-8


def test_h_tend_vers_infini_moyenne_ponderee():
    q_brut = np.array([0.1, 0.2, 0.3])
    poids = np.array([0.5, 0.25, 0.25])
    q_lisse = whittaker_henderson_1d(q_brut, poids, h=1e10, z=1)
    moyenne_attendue = 0.5 * 0.1 + 0.25 * 0.2 + 0.25 * 0.3  # = 0.175
    assert moyenne_attendue == pytest.approx(0.175)
    assert np.allclose(q_lisse, moyenne_attendue, atol=1e-4)


def test_fonction_affine_z2_invariante_quel_que_soit_h():
    x = np.arange(10, dtype=float)
    q_brut = 0.01 + 0.002 * x  # affine en x => Δ²q = 0 exactement
    poids = np.full_like(x, 1.0 / len(x))
    for h in (0.0, 1.0, 1e6):
        q_lisse = whittaker_henderson_1d(q_brut, poids, h=h, z=2)
        assert np.allclose(q_lisse, q_brut, atol=1e-8)
