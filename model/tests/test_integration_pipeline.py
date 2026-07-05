"""Test T15 — Pipeline d'intégration bout en bout (spec_model.md, section 7).

Vérifie que les méthodes SMR, Logit et Dérive, une fois enchaînées avec la
fermeture de table et les tests de validation, produisent des résultats
cohérents sur un jeu de données synthétique avec une mortalité vraie connue.
"""
import numpy as np
import pytest

from model.common import expit, q_to_phi, phi_to_q
from model.step07_smr import calculer_smr, table_smr
from model.step08_logit import estimer_parametres_logit, table_logit
from model.step09_derive import appliquer_derives_reference
from model.step10_fermeture import fermeture_denuit_goderniaux
from model.step11_tests_validation import calculer_test_signes

SMR_VRAI = 0.9


def _table_reference(x):
    """Table de référence synthétique q_ref(x) = expit(-9 + 0.09*x), croissante
    en âge, plausible sur [40;85]."""
    return expit(-9.0 + 0.09 * x)


def test_pipeline_smr_logit_derive_sur_donnees_synthetiques():
    rng = np.random.default_rng(2024)
    x = np.arange(40, 86, dtype=float)  # plage de positionnement [40;85]
    n_ages = len(x)
    q_ref = _table_reference(x)
    q_vrai = SMR_VRAI * q_ref  # mortalité vraie du portefeuille (construction q-multiplicative)

    L = np.full(n_ages, 1_000_000.0)  # grande exposition pour réduire le bruit d'échantillonnage
    D = rng.binomial(L.astype(int), q_vrai).astype(float)
    E = L.copy()

    # --- Méthode SMR ---
    smr_hat = calculer_smr(D, L, q_ref)
    # NOTE: le SMR est estimé via des décès attendus L*phi_ref (approximation
    # de Poisson), alors que q_vrai = SMR_VRAI*q_ref est construit sur les
    # PROBABILITÉS (pas les forces de mortalité). Comme phi_ref = -ln(1-q_ref)
    # > q_ref dès que q_ref n'est pas négligeable (ce qui est le cas aux âges
    # élevés de la plage 40-85), le SMR estimé est structurellement inférieur
    # à SMR_VRAI. Ce n'est pas un défaut d'implémentation mais une limite
    # documentée de la méthode SMR elle-même (spec étape 7, "Limites de la
    # méthode SMR" : la relation multiplicative constante entre mortalité
    # observée et de référence n'est qu'une approximation). On compare donc au
    # SMR théorique exact (espérance sans bruit d'échantillonnage), avec une
    # tolérance ne couvrant que le bruit résiduel (L très grand).
    smr_theorique = np.sum(L * q_vrai) / np.sum(L * q_to_phi(q_ref))
    assert smr_theorique == pytest.approx(0.847, abs=0.01)
    assert smr_hat == pytest.approx(smr_theorique, abs=0.01)
    q_hat_smr = table_smr(smr_hat, q_ref)

    # --- Méthode Logit ---
    q_brut = D / E
    alpha_hat, beta_hat = estimer_parametres_logit(q_brut, q_ref, poids=E)
    assert alpha_hat == pytest.approx(1.0, abs=0.05)
    q_hat_logit = table_logit(alpha_hat, beta_hat, q_ref)
    # Sur la plage centrale, la table Logit doit être proche de q_vrai (le
    # modèle relationnel logit(q)=alpha*logit(q_ref)+beta approxime très bien
    # une relation multiplicative simple sur cette plage, cf. test T6).
    zone_centrale = slice(5, -5)
    np.testing.assert_allclose(
        q_hat_logit[zone_centrale], q_vrai[zone_centrale],
        atol=0.01 * q_vrai.max()
    )

    # --- Méthode Dérive ---
    phi_x_2007 = q_to_phi(q_brut)
    phi_ref_2007 = q_to_phi(q_ref)
    phi_ref_2008 = q_to_phi(q_ref * 0.98)
    phi_2008 = appliquer_derives_reference(phi_x_2007, phi_ref_2007, phi_ref_2008)
    q_derive_2008 = phi_to_q(phi_2008)
    # La dérive de -2% appliquée aux forces de mortalité de référence doit se
    # retrouver (approximativement, via la conversion q<->phi) sur la table
    # projetée.
    assert np.mean(q_derive_2008 / q_brut) == pytest.approx(0.98, abs=0.01)

    # --- Fermeture (les méthodes SMR et Logit) : q_130=1, continuité, croissance ---
    for q_hat in (q_hat_smr, q_hat_logit):
        q_85 = q_hat[-1]
        x_fermeture = np.linspace(85.0, 130.0, 50)
        q_ferme = fermeture_denuit_goderniaux(q_85, x_fermeture)
        assert q_ferme[0] == pytest.approx(q_85, abs=1e-9)
        assert q_ferme[-1] == pytest.approx(1.0, abs=1e-9)
        assert np.all(np.diff(q_ferme) >= 0)

    # --- Tests de validation (étape 11) : pas d'anomalie flagrante ---
    # NOTE: on applique le test des signes à la méthode Logit, pas SMR : la
    # méthode SMR souffre ici du biais structurel documenté ci-dessus
    # (q_hat_smr systématiquement inférieur à q_brut), ce que le test des
    # signes détecterait à juste titre comme une anomalie — ce n'est pas le
    # comportement que ce test cherche à vérifier ici.
    resultat_signes = calculer_test_signes(q_hat_logit, q_brut)
    assert abs(resultat_signes["xi"]) < 3.0
