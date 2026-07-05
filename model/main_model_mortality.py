"""
main_model_mortality.py — Orchestration de la pipeline complète.

Référence : specifications/spec_model.md, section 1 "Pipeline global" et
section 4 (étapes 1 à 14).

Enchaîne les modules step01_* à step14_* pour produire, à partir de données
agrégées (D, E par âge et année) et d'une table de référence, les tables de
mortalité prospectives ajustées par les trois méthodes (SMR, Logit, Dérive),
avec fermeture de table, tests de validation et coefficients d'amélioration.

Portée de la fonction principale executer_pipeline_complet() : étapes 3/4
(taux bruts), 5 (lissage WH, diagnostic), 7/8/9 (positionnement), 10
(fermeture), 11 (tests) et 12 (longévité) — c'est-à-dire le cœur de
"construction de la table" (spec section 1, blocs B à G).

Hors de cette fonction, mais disponibles séparément dans ce même script :
    preparer_donnees_depuis_individus  -- étapes 1+2+3, à partir de données
                                          individuelles brutes (spec §2.1)
    executer_backtesting_reference    -- étape 6 (validation/choix de q_ref,
                                          nécessite une année de test hors
                                          fenêtre de positionnement)
    executer_suivi_dynamique_annuel   -- étape 13 (suivi hors construction,
                                          processus récurrent de contrôle)
    executer_erreur_estimation        -- étape 14 (Monte-Carlo, coûteux),
                                          appelable séparément ou via le flag
                                          `calculer_erreur_estimation` de la
                                          fonction principale.

# HYPOTHÈSE: les étapes 1 (nettoyage) et 2 (agrégation) opèrent sur des
# données individuelles brutes dont le schéma exact dépend du régime étudié
# (spec §2.1). La fonction principale de ce script prend directement en
# entrée les données déjà agrégées (D, E par âge/année), conformément à la
# spec §2.2 ("Données agrégées (entrées effectives du cœur de calcul)") : ce
# sont les données individuelles qui sont la préparation en amont, pas le
# cœur du modèle. `preparer_donnees_depuis_individus` reste disponible pour
# les appelants partant de données individuelles.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from model.common import q_to_phi, phi_to_q, expit
from model.step01_nettoyage import (
    concatener_fichiers_annuels,
    supprimer_doublons_exacts,
    corriger_sexe,
)
from model.step02_agregation import agreger_effectifs_et_deces
from model.step03_exposition import exposition_actuarielle
from model.step04_taux_bruts import taux_brut_hoem, variance_taux_brut
from model.step05_whittaker_henderson import whittaker_henderson_1d
from model.step06_backtesting import (
    agreger_lois_par_exposition,
    test_chi2_backtesting,
    calibrer_drift,
)
from model.step07_smr import calculer_smr, table_smr, variance_smr
from model.step08_logit import estimer_parametres_logit, table_logit
from model.step09_derive import (
    selectionner_p_lambda_par_aic,
    lisser_table_moment_loess,
    projeter_table_moment,
)
from model.step10_fermeture import fermeture_denuit_goderniaux
from model.step11_tests_validation import (
    calculer_test_smr_byar,
    calculer_test_signes,
    calculer_test_runs,
    statistique_chi2_ajustement,
    r_carre,
    mape,
    deviance_totale,
)
from model.step12_derive_longevite import coefficient_amelioration
from model.step13_suivi_dynamique import smr_annuel, decision_suivi
from model.step14_erreur_estimation import (
    simuler_taux_bruts,
    coefficient_variation,
    simuler_parametres_logit,
)

METHODES = ("SMR", "Logit", "Derive")


# ---------------------------------------------------------------------------
# Structures de données d'entrée
# ---------------------------------------------------------------------------

@dataclass
class DonneesPortefeuille:
    """Données agrégées d'entrée du modèle, pour un sexe donné, sur la plage
    d'âges et d'années d'observation (spec section 2.2).

    ages, annees : bornes des axes des matrices D et E (âges/années entiers,
        strictement croissants, sans trou).
    D : décès, matrice de forme (len(ages), len(annees)).
    E : exposition au risque, même forme (spec étape 3 ; à calculer en amont
        avec exposition_actuarielle si l'on ne dispose que des effectifs
        n_x^t — voir calculer_exposition_portefeuille ci-dessous).

    # HYPOTHÈSE: la spec (zone d'ombre Z13) documente l'usage tantôt de L
    # (effectif), tantôt de E (exposition) selon les formules du mémoire. On
    # retient ici la convention unique décidée dans la spec : E partout (E
    # sert aussi de "L" dans les formules qui l'utilisent, ex. test du SMR,
    # test des signes, tests de proximité de l'étape 11).
    """
    sexe: str
    ages: np.ndarray
    annees: np.ndarray
    D: np.ndarray
    E: np.ndarray

    def __post_init__(self):
        self.ages = np.asarray(self.ages, dtype=int)
        self.annees = np.asarray(self.annees, dtype=int)
        self.D = np.asarray(self.D, dtype=float)
        self.E = np.asarray(self.E, dtype=float)
        forme_attendue = (len(self.ages), len(self.annees))
        if self.D.shape != forme_attendue or self.E.shape != forme_attendue:
            raise ValueError(
                f"D et E doivent être de forme {forme_attendue} "
                f"(len(ages) x len(annees)), reçu D={self.D.shape}, E={self.E.shape}"
            )

    def idx_age(self, age: int) -> int:
        return int(np.searchsorted(self.ages, age))

    def idx_annee(self, annee: int) -> int:
        return int(np.searchsorted(self.annees, annee))

    def sous_plage(self, age_min: int, age_max: int, annee_min: int, annee_max: int
                    ) -> "DonneesPortefeuille":
        """Restreint les données à une sous-plage d'âges/années (bornes incluses)."""
        masque_age = (self.ages >= age_min) & (self.ages <= age_max)
        masque_annee = (self.annees >= annee_min) & (self.annees <= annee_max)
        return DonneesPortefeuille(
            sexe=self.sexe,
            ages=self.ages[masque_age],
            annees=self.annees[masque_annee],
            D=self.D[np.ix_(masque_age, masque_annee)],
            E=self.E[np.ix_(masque_age, masque_annee)],
        )


@dataclass
class TableReference:
    """Table de mortalité de référence externe (spec section 2.3), sur une
    plage d'âges et d'années donnée (typiquement [30;130] x [2007;2060])."""
    ages: np.ndarray
    annees: np.ndarray
    q: np.ndarray  # forme (len(ages), len(annees))

    def __post_init__(self):
        self.ages = np.asarray(self.ages, dtype=int)
        self.annees = np.asarray(self.annees, dtype=int)
        self.q = np.asarray(self.q, dtype=float)
        forme_attendue = (len(self.ages), len(self.annees))
        if self.q.shape != forme_attendue:
            raise ValueError(f"q doit être de forme {forme_attendue}, reçu {self.q.shape}")

    def idx_age(self, age: int) -> int:
        return int(np.searchsorted(self.ages, age))

    def idx_annee(self, annee: int) -> int:
        return int(np.searchsorted(self.annees, annee))

    def sous_plage(self, ages_cibles: np.ndarray, annees_cibles: np.ndarray) -> np.ndarray:
        """Sous-matrice q_ref pour les âges/années cibles (doivent être un
        sous-ensemble strict des axes de la table)."""
        idx_age = np.searchsorted(self.ages, ages_cibles)
        idx_annee = np.searchsorted(self.annees, annees_cibles)
        return self.q[np.ix_(idx_age, idx_annee)]


@dataclass
class ConfigurationPipeline:
    """Paramètres du modèle (spec section 3 et annexe YAML, paramètres P1 à
    P17). Les valeurs par défaut reprennent, lorsqu'elles existent, les
    "valeur_memoire" de l'annexe (calibrées dans le mémoire pour son propre
    jeu de données) — à recalibrer pour tout autre portefeuille.
    """
    # --- Whittaker-Henderson (étape 5, diagnostic) ---
    z_whittaker: int = 1                       # P1
    h_whittaker: float = 6.0                   # P2
    age_max_chi2_whittaker: int = 85           # P3

    # --- Positionnement (étapes 7-9) : plage d'ajustement x*, t* ---
    age_min_positionnement: int = 40           # P4
    age_max_positionnement: int = 85           # P4
    annee_min_positionnement: int = 2007       # P5
    annee_max_positionnement: int = 2011       # P5

    # --- Méthode Dérive / Loess (étape 9) ---
    degre_loess_p: int | None = None           # P8 (None => sélection par AIC)
    fenetre_loess_lambda: int | None = None    # P9 (None => sélection par AIC)
    candidats_p_loess: tuple = (0, 1, 2, 3)
    candidats_lambda_loess: tuple = (11, 15, 19, 23, 27, 31, 35, 39)

    # --- Fermeture de table (étape 10) ---
    age_fermeture: int = 85                    # P11
    age_max_table: int = 130                   # P12

    # --- Tests de validation (étape 11) ---
    seuil_confiance_tests: float = 0.995       # P13

    # --- Erreur d'estimation (étape 14, optionnelle) ---
    K_simulations_taux: int = 1000             # P14
    K_simulations_parametres: int = 10000      # P15
    alpha_confiance: float = 0.05              # P16


# ---------------------------------------------------------------------------
# Préparation optionnelle depuis des données individuelles (étapes 1+2+3)
# ---------------------------------------------------------------------------

def calculer_exposition_portefeuille(L: np.ndarray, D: np.ndarray) -> np.ndarray:
    """Calcule l'exposition actuarielle E[x,t] (spec étape 3) à partir des
    effectifs présents n_x^t (matrice L, forme (n_ages, n_annees+1) : une
    colonne de plus que D pour disposer de n_x^{t+1}) et des décès D[x,t].

    exp_x^t = (n_x^t + n_x^{t+1} + d_x^t) / 2
    """
    L = np.asarray(L, dtype=float)
    D = np.asarray(D, dtype=float)
    if L.shape[1] != D.shape[1] + 1:
        raise ValueError(
            "L doit avoir une colonne (année) de plus que D pour fournir n_x^{t+1} "
            f"(reçu L={L.shape}, D={D.shape})"
        )
    return exposition_actuarielle(L[:, :-1], L[:, 1:], D)


def preparer_donnees_depuis_individus(fichiers_par_annee: dict[int, pd.DataFrame],
                                       sexe: str,
                                       colonne_age: str = "age",
                                       colonne_annee: str = "annee_observation",
                                       colonne_sexe: str = "sexe",
                                       colonne_deces: str = "deces_dans_annee"
                                       ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Chaîne les étapes 1 (nettoyage), 2 (agrégation) et 3 (exposition) à
    partir de fichiers individuels annuels bruts (spec §2.1), pour un sexe
    donné.

    fichiers_par_annee : dict {annee: DataFrame individuel} déjà filtré sur le
    sexe souhaité (ou contenant la colonne colonne_sexe pour filtrage interne).

    Retourne (ages, annees, D, E) prêts à construire une DonneesPortefeuille.

    NOTE: cette fonction ne réalise que les traitements univoques de l'étape 1
    (doublons exacts, sexe hors {1,2}) ; les contrôles qualitatifs (§4 étape 1,
    points 5-6) restent à la charge de l'appelant via step01_nettoyage.
    """
    df = concatener_fichiers_annuels(list(fichiers_par_annee.values()))
    df = supprimer_doublons_exacts(df)
    df = corriger_sexe(df, colonne_sexe=colonne_sexe)
    df = df[df[colonne_sexe] == (1 if sexe == "M" else 2)]

    n, D = agreger_effectifs_et_deces(df, colonne_age=colonne_age,
                                       colonne_annee=colonne_annee,
                                       colonne_deces=colonne_deces)

    annees_n = np.array(sorted(set(n.index.get_level_values("annee"))))
    annees_D = annees_n[:-1]  # la dernière année de n ne sert qu'à calculer E de l'avant-dernière
    ages = np.array(sorted(set(n.index.get_level_values("age"))))

    L_mat = np.full((len(ages), len(annees_n)), np.nan)
    for i, age in enumerate(ages):
        for j, annee in enumerate(annees_n):
            L_mat[i, j] = n.get((age, annee), 0.0)

    D_mat = np.full((len(ages), len(annees_D)), 0.0)
    for i, age in enumerate(ages):
        for j, annee in enumerate(annees_D):
            D_mat[i, j] = D.get((age, annee), 0.0)

    E_mat = calculer_exposition_portefeuille(L_mat, D_mat)
    return ages, annees_D, D_mat, E_mat


# ---------------------------------------------------------------------------
# Étape 5 (diagnostic) : lissage Whittaker-Henderson par année
# ---------------------------------------------------------------------------

def lisser_whittaker_henderson_par_annee(donnees: DonneesPortefeuille,
                                          config: ConfigurationPipeline) -> dict[int, np.ndarray]:
    """Lisse les taux bruts par année d'observation (spec étape 5), utilisé
    comme diagnostic pour l'analyse de la mortalité passée (production de
    données intermédiaires) — ne conditionne pas le choix de la table de
    référence, déjà fournie en entrée de la pipeline.

    Retourne un dict {annee: q_lisse (array par âge)}.
    """
    resultats = {}
    for j, annee in enumerate(donnees.annees):
        E_annee = donnees.E[:, j]
        D_annee = donnees.D[:, j]
        q_brut_annee = taux_brut_hoem(D_annee, E_annee)
        q_brut_annee = np.nan_to_num(q_brut_annee, nan=0.0)
        poids = np.where(np.sum(E_annee) > 0, E_annee / np.sum(E_annee), 0.0)
        resultats[int(annee)] = whittaker_henderson_1d(
            q_brut_annee, poids, h=config.h_whittaker, z=config.z_whittaker
        )
    return resultats


# ---------------------------------------------------------------------------
# Fonction principale : construction des tables par les trois méthodes
# ---------------------------------------------------------------------------

def _fermer_table(q_partielle: np.ndarray, ages_partiels: np.ndarray,
                   config: ConfigurationPipeline) -> tuple[np.ndarray, np.ndarray]:
    """Complète une table partielle (définie jusqu'à age_fermeture) par la
    fermeture de Denuit-Goderniaux (spec étape 10) jusqu'à age_max_table.

    Retourne (ages_completes, q_completes).
    """
    masque_retenu = ages_partiels <= config.age_fermeture
    ages_retenus = ages_partiels[masque_retenu]
    q_retenus = q_partielle[masque_retenu]

    q_85 = q_partielle[np.searchsorted(ages_partiels, config.age_fermeture)]
    ages_fermeture = np.arange(config.age_fermeture + 1, config.age_max_table + 1)
    q_fermeture = fermeture_denuit_goderniaux(
        q_85, ages_fermeture, x_max=float(config.age_max_table),
        x_fermeture=float(config.age_fermeture),
    )

    ages_completes = np.concatenate([ages_retenus, ages_fermeture])
    q_completes = np.concatenate([q_retenus, q_fermeture])
    return ages_completes, q_completes


def _construire_table_methode_par_annee(q_partielle_par_annee: dict[int, np.ndarray],
                                         ages_partiels: np.ndarray,
                                         annees: np.ndarray,
                                         config: ConfigurationPipeline
                                         ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Applique _fermer_table à chaque année et empile le résultat en une
    matrice (ages_completes x annees).
    """
    ages_completes = None
    colonnes = []
    for annee in annees:
        ages_c, q_c = _fermer_table(q_partielle_par_annee[int(annee)], ages_partiels, config)
        if ages_completes is None:
            ages_completes = ages_c
        colonnes.append(q_c)
    return ages_completes, annees, np.column_stack(colonnes)


def executer_pipeline_complet(donnees: DonneesPortefeuille,
                               reference: TableReference,
                               config: ConfigurationPipeline | None = None,
                               calculer_erreur_estimation: bool = False,
                               ) -> dict:
    """Point d'entrée principal : exécute la pipeline complète de
    construction des tables de mortalité prospectives par ajustement (spec
    section 1, blocs B à G ; section 4, étapes 3/4, 5, 7/8/9, 10, 11, 12).

    donnees : données agrégées (D, E) du portefeuille, sur la plage
        d'observation complète disponible.
    reference : table de mortalité de référence externe (q_ref), sur sa
        plage complète (typiquement [30;130] x [2007;2060]).
    config : paramètres du modèle (spec section 3) ; valeurs par défaut si
        omis.
    calculer_erreur_estimation : si True, exécute en plus l'étape 14
        (Monte-Carlo, coûteux en temps de calcul) et ajoute son résultat sous
        la clé "erreur_estimation".

    Retourne un dict structuré avec toutes les données intermédiaires
    produites, dont la clé "table_longue" (DataFrame au format attendu par
    la spec section 5).
    """
    if config is None:
        config = ConfigurationPipeline()

    # --- Bloc B (étape 4) : taux bruts et variance, sur toute la plage observée ---
    q_brut = taux_brut_hoem(donnees.D, donnees.E)
    variance_q_brut = variance_taux_brut(np.nan_to_num(q_brut), donnees.E)

    # --- Bloc C (étape 5) : lissage Whittaker-Henderson, diagnostic annuel ---
    whittaker_henderson = lisser_whittaker_henderson_par_annee(donnees, config)

    # --- Restriction à la fenêtre de positionnement x*, t* (spec P4/P5) ---
    fenetre = donnees.sous_plage(
        config.age_min_positionnement, config.age_max_positionnement,
        config.annee_min_positionnement, config.annee_max_positionnement,
    )
    q_ref_fenetre = reference.sous_plage(fenetre.ages, fenetre.annees)

    D_flat = fenetre.D.ravel()
    E_flat = fenetre.E.ravel()
    q_ref_flat = q_ref_fenetre.ravel()
    q_brut_fenetre = taux_brut_hoem(fenetre.D, fenetre.E)
    q_brut_flat = q_brut_fenetre.ravel()

    masque_valide = ~np.isnan(q_brut_flat) & (q_ref_flat > 0) & (q_ref_flat < 1)

    # --- Bloc D : méthode 1, SMR (étape 7) ---
    smr_hat = calculer_smr(D_flat[masque_valide], E_flat[masque_valide], q_ref_flat[masque_valide])
    deces_attendus_smr = float(np.sum(E_flat[masque_valide] * q_to_phi(q_ref_flat[masque_valide])))
    var_smr = variance_smr(smr_hat, deces_attendus_smr)

    q_smr_ref_complet = table_smr(smr_hat, reference.q)  # sur toute la plage de reference.ages/annees
    q_smr_par_annee = {
        int(a): q_smr_ref_complet[:, reference.idx_annee(a)] for a in reference.annees
    }
    ages_smr, annees_smr, table_smr_matrice = _construire_table_methode_par_annee(
        q_smr_par_annee, reference.ages, reference.annees, config
    )

    # --- Bloc D : méthode 2, Logit (étape 8) ---
    alpha_hat, beta_hat = estimer_parametres_logit(
        q_brut_flat[masque_valide], q_ref_flat[masque_valide], poids=E_flat[masque_valide]
    )
    q_logit_ref_complet = table_logit(alpha_hat, beta_hat, reference.q)
    q_logit_par_annee = {
        int(a): q_logit_ref_complet[:, reference.idx_annee(a)] for a in reference.annees
    }
    ages_logit, annees_logit, table_logit_matrice = _construire_table_methode_par_annee(
        q_logit_par_annee, reference.ages, reference.annees, config
    )

    # --- Bloc D : méthode 3, Dérive (étape 9) ---
    ages_derive_obs = fenetre.ages  # table du moment restreinte à la plage observée [40;85]
    D_moment = np.sum(fenetre.D, axis=1)  # agrégation sur les années du positionnement (étape 9a)
    E_moment = np.sum(fenetre.E, axis=1)

    p_choisi, lambda_choisi = config.degre_loess_p, config.fenetre_loess_lambda
    resultat_aic = None
    if p_choisi is None or lambda_choisi is None:
        meilleur, _ = selectionner_p_lambda_par_aic(
            ages_derive_obs, D_moment, E_moment,
            config.candidats_p_loess, config.candidats_lambda_loess,
        )
        p_choisi = p_choisi if p_choisi is not None else meilleur["p"]
        lambda_choisi = lambda_choisi if lambda_choisi is not None else meilleur["lambda"]
        resultat_aic = meilleur

    phi_moment_t0 = q_to_phi(lisser_table_moment_loess(ages_derive_obs, D_moment, E_moment,
                                                        p=p_choisi, lam=lambda_choisi))

    # HYPOTHÈSE: t0 = première année de la fenêtre de positionnement (spec
    # étape 9e/10a : "l'année de base t0 = 2007"). La méthode Dérive ne
    # produit de table qu'à partir de age_min_positionnement (spec §4 étape 9,
    # zone d'ombre "Sorties ... sur [30 ou 40 ; 130]" laissée ambiguë) : par
    # choix conservateur, on ne l'extrapole pas en-dessous de la plage
    # observée, contrairement à SMR/Logit qui restent définis par construction
    # sur toute la plage de la référence.
    t0 = int(config.annee_min_positionnement)
    phi_ref_derive = {
        int(a): q_to_phi(reference.sous_plage(ages_derive_obs, np.array([a])).ravel())
        for a in reference.annees if a >= t0
    }
    phi_moment_projete = projeter_table_moment(
        phi_moment_t0, phi_ref_derive, t0=t0, t_max=int(reference.annees.max())
    )
    q_derive_par_annee = {t: phi_to_q(phi_moment_projete[t]) for t in phi_moment_projete}
    annees_derive = np.array(sorted(q_derive_par_annee.keys()))
    ages_derive, annees_derive, table_derive_matrice = _construire_table_methode_par_annee(
        q_derive_par_annee, ages_derive_obs, annees_derive, config
    )

    # --- Bloc F (étape 11) : tests de validation sur la fenêtre de positionnement ---
    tests_validation = _executer_tests_validation(
        fenetre, q_ref_fenetre, smr_hat, alpha_hat, beta_hat,
        ages_derive_obs, D_moment, E_moment, phi_moment_t0, config,
    )

    # --- Bloc G (étape 12) : coefficients d'amélioration, par méthode ---
    coefficients_amelioration = {
        "SMR": _ameliorations_matrice(table_smr_matrice),
        "Logit": _ameliorations_matrice(table_logit_matrice),
        "Derive": _ameliorations_matrice(table_derive_matrice),
    }

    # --- Table longue (spec section 5) ---
    table_longue = _construire_table_longue(
        donnees.sexe,
        {
            "SMR": (ages_smr, annees_smr, table_smr_matrice),
            "Logit": (ages_logit, annees_logit, table_logit_matrice),
            "Derive": (ages_derive, annees_derive, table_derive_matrice),
        },
    )

    resultats = {
        "config": config,
        "taux_bruts": q_brut,
        "variance_taux_bruts": variance_q_brut,
        "whittaker_henderson": whittaker_henderson,
        "smr": {
            "parametre": smr_hat, "variance": var_smr,
            "ages": ages_smr, "annees": annees_smr, "table": table_smr_matrice,
        },
        "logit": {
            "alpha": alpha_hat, "beta": beta_hat,
            "ages": ages_logit, "annees": annees_logit, "table": table_logit_matrice,
        },
        "derive": {
            "p": p_choisi, "lambda": lambda_choisi, "selection_aic": resultat_aic,
            "ages": ages_derive, "annees": annees_derive, "table": table_derive_matrice,
        },
        "tests_validation": tests_validation,
        "coefficients_amelioration": coefficients_amelioration,
        "table_longue": table_longue,
    }

    if calculer_erreur_estimation:
        resultats["erreur_estimation"] = executer_erreur_estimation(
            fenetre, q_ref_fenetre, alpha_hat, beta_hat, config
        )

    return resultats


def _ameliorations_matrice(table_matrice: np.ndarray) -> np.ndarray:
    """Coefficients d'amélioration (spec étape 12) entre années consécutives
    d'une table complète (ages x annees). Colonne j correspond à la dérive
    entre l'année j et l'année j+1 ; forme (n_ages, n_annees-1)."""
    return coefficient_amelioration(table_matrice[:, :-1], table_matrice[:, 1:])


def _executer_tests_validation(fenetre: DonneesPortefeuille, q_ref_fenetre: np.ndarray,
                                smr_hat: float, alpha_hat: float, beta_hat: float,
                                ages_derive_obs: np.ndarray, D_moment: np.ndarray,
                                E_moment: np.ndarray, phi_moment_t0: np.ndarray,
                                config: ConfigurationPipeline) -> pd.DataFrame:
    """Étape 11 : calcule la batterie de tests de proximité/régularité pour
    les trois méthodes, sur la fenêtre de positionnement (années où les
    observations existent). Retourne un DataFrame indexé par méthode.
    """
    lignes = []

    q_brut_fenetre = taux_brut_hoem(fenetre.D, fenetre.E)
    q_smr_fenetre = table_smr(smr_hat, q_ref_fenetre)
    q_logit_fenetre = table_logit(alpha_hat, beta_hat, q_ref_fenetre)

    for nom_methode, q_hat_fenetre in (("SMR", q_smr_fenetre), ("Logit", q_logit_fenetre)):
        phi_hat_fenetre = q_to_phi(np.clip(q_hat_fenetre, 1e-12, 1 - 1e-12))
        masque = ~np.isnan(q_brut_fenetre.ravel())
        D_flat, E_flat = fenetre.D.ravel()[masque], fenetre.E.ravel()[masque]
        phi_flat = phi_hat_fenetre.ravel()[masque]
        q_flat_obs = q_brut_fenetre.ravel()[masque]
        q_flat_hat = q_hat_fenetre.ravel()[masque]

        test_smr = calculer_test_smr_byar(float(np.sum(D_flat)), float(np.sum(E_flat * phi_flat)))
        test_signes = calculer_test_signes(q_flat_hat, q_flat_obs)
        signes = np.sign(q_flat_hat - q_flat_obs)
        test_runs = calculer_test_runs(signes)

        lignes.append({
            "methode": nom_methode,
            "chi2": statistique_chi2_ajustement(D_flat, E_flat, phi_flat),
            "R2": r_carre(D_flat, E_flat, phi_flat),
            "MAPE": mape(D_flat, E_flat, phi_flat),
            "deviance": deviance_totale(D_flat, E_flat, phi_flat),
            "SMR_test": test_smr["SMR"], "SMR_test_H0_acceptee": test_smr["H0_acceptee"],
            "signes_xi": test_signes["xi"], "signes_H0_acceptee": test_signes["H0_acceptee"],
            "runs_xi": test_runs["xi"], "runs_H0_acceptee": test_runs["H0_acceptee"],
        })

    # Méthode Dérive : comparaison sur la table du moment agrégée (spec étape 9a),
    # pas sur la fenêtre (age,annee) complète, puisque la méthode lisse
    # directement les données agrégées sur toute la période de positionnement.
    phi_hat_moment = phi_moment_t0
    test_smr_derive = calculer_test_smr_byar(
        float(np.sum(D_moment)), float(np.sum(E_moment * phi_hat_moment))
    )
    q_hat_moment = phi_to_q(phi_hat_moment)
    q_obs_moment = taux_brut_hoem(D_moment, E_moment)
    test_signes_derive = calculer_test_signes(q_hat_moment, q_obs_moment)
    signes_derive = np.sign(q_hat_moment - q_obs_moment)
    test_runs_derive = calculer_test_runs(signes_derive)

    lignes.append({
        "methode": "Derive",
        "chi2": statistique_chi2_ajustement(D_moment, E_moment, phi_hat_moment),
        "R2": r_carre(D_moment, E_moment, phi_hat_moment),
        "MAPE": mape(D_moment, E_moment, phi_hat_moment),
        "deviance": deviance_totale(D_moment, E_moment, phi_hat_moment),
        "SMR_test": test_smr_derive["SMR"], "SMR_test_H0_acceptee": test_smr_derive["H0_acceptee"],
        "signes_xi": test_signes_derive["xi"], "signes_H0_acceptee": test_signes_derive["H0_acceptee"],
        "runs_xi": test_runs_derive["xi"], "runs_H0_acceptee": test_runs_derive["H0_acceptee"],
    })

    return pd.DataFrame(lignes).set_index("methode")


def _construire_table_longue(sexe: str, tables: dict[str, tuple]) -> pd.DataFrame:
    """Assemble la table longue finale (spec section 5) : colonnes sexe,
    methode, age, annee, qx, phi_x, lx.

    # HYPOTHÈSE: lx est calculé ici comme une table de survie PÉRIODIQUE (à
    # année calendaire fixée, cumul des q de cette seule colonne) — la spec ne
    # précise pas si lx doit être une table du moment ou générationnelle
    # (diagonale) ; la table du moment est la convention la plus simple et la
    # plus standard par défaut. Pour une lecture générationnelle, réutiliser
    # step11_tests_validation.survivants_generationnels sur une diagonale
    # extraite de cette table longue.
    """
    blocs = []
    for methode, (ages, annees, matrice) in tables.items():
        for j, annee in enumerate(annees):
            q_colonne = matrice[:, j]
            phi_colonne = q_to_phi(np.clip(q_colonne, 0.0, 1.0 - 1e-15))
            l_colonne = 100_000.0 * np.concatenate([[1.0], np.cumprod(1.0 - q_colonne[:-1])])
            blocs.append(pd.DataFrame({
                "sexe": sexe, "methode": methode, "age": ages, "annee": int(annee),
                "qx": q_colonne, "phi_x": phi_colonne, "lx": l_colonne,
            }))
    return pd.concat(blocs, ignore_index=True)


# ---------------------------------------------------------------------------
# Fonctions optionnelles, hors du flux principal
# ---------------------------------------------------------------------------

def executer_backtesting_reference(q_lisses_par_annee: dict[int, np.ndarray],
                                    E_par_annee: dict[int, np.ndarray],
                                    D_annee_test: np.ndarray, E_annee_test: np.ndarray,
                                    seuil: float = 0.995) -> dict:
    """Étape 6 : validation rétroactive (backtesting) de la loi agrégée sur
    une année de test hors fenêtre de positionnement, et calibration d'un
    drift si le test échoue (spec étape 6). Non appelée par
    executer_pipeline_complet (nécessite une année supplémentaire de données,
    typiquement exclue de l'estimation pour ce contrôle).
    """
    q_barre = agreger_lois_par_exposition(q_lisses_par_annee, E_par_annee)
    resultat_test = test_chi2_backtesting(D_annee_test, E_annee_test, q_barre, seuil=seuil)
    resultat = {"q_barre": q_barre, "test_chi2": resultat_test}
    if not resultat_test["H0_acceptee"]:
        resultat["drift"] = calibrer_drift(D_annee_test, E_annee_test, q_barre, seuil=seuil)
        resultat["q_barre_ajustee"] = resultat["drift"] * q_barre
    return resultat


def executer_suivi_dynamique_annuel(D_annee: np.ndarray, E_annee: np.ndarray,
                                     q_ref_annee: np.ndarray, historique_smr: np.ndarray,
                                     smr_global_precedent: float,
                                     seuil_ecart_global: float = 0.05) -> dict:
    """Étape 13 : suivi dynamique annuel de la qualité de l'ajustement, sans
    reconstruire la table chaque année (spec étape 13). Non appelée par
    executer_pipeline_complet (processus récurrent, à exécuter chaque nouvelle
    année d'observation disponible, après mise en production d'une table).
    """
    smr_t = smr_annuel(D_annee, E_annee, q_ref_annee)
    smr_global_nouveau = smr_annuel(D_annee, E_annee, q_ref_annee)  # à recalculer sur l'historique complet côté appelant
    decision = decision_suivi(smr_t, historique_smr, smr_global_precedent,
                               smr_global_nouveau, seuil_ecart_global)
    return {"smr_t": smr_t, "decision": decision}


def executer_erreur_estimation(fenetre: DonneesPortefeuille, q_ref_fenetre: np.ndarray,
                                alpha_hat: float, beta_hat: float,
                                config: ConfigurationPipeline) -> dict:
    """Étape 14 : quantification de l'erreur d'estimation par Monte-Carlo,
    pour les taux bruts (14a) et pour les paramètres du modèle Logit (14b).
    Coûteux (K_simulations_taux et K_simulations_parametres simulations) :
    appelé uniquement si calculer_erreur_estimation=True.
    """
    rng = np.random.default_rng()
    q_brut_fenetre = taux_brut_hoem(fenetre.D, fenetre.E)

    # 14a : coefficient de variation par (âge, année) sur la fenêtre de positionnement.
    cv = np.full(fenetre.D.shape, np.nan)
    for i in range(fenetre.D.shape[0]):
        for j in range(fenetre.D.shape[1]):
            q_ij = q_brut_fenetre[i, j]
            n_ij = fenetre.E[i, j]
            if np.isnan(q_ij) or n_ij <= 0:
                continue
            simulations = simuler_taux_bruts(q_ij, int(n_ij), config.K_simulations_taux, rng=rng)
            cv[i, j] = coefficient_variation(simulations)

    # 14b : dispersion des paramètres du modèle Logit.
    parametres_simules = simuler_parametres_logit(
        q_ref_fenetre.ravel(), fenetre.E.ravel(), alpha_hat, beta_hat,
        config.K_simulations_parametres, rng=rng,
    )

    return {
        "coefficient_variation_taux_bruts": cv,
        "parametres_logit_simules": parametres_simules,
        "alpha_ecart_type": float(np.std(parametres_simules[:, 0])),
        "beta_ecart_type": float(np.std(parametres_simules[:, 1])),
    }


# ---------------------------------------------------------------------------
# Génération de données synthétiques de démonstration (pas de données réelles
# disponibles pour ce mémoire confidentiel — cf. specifications/spec_model.md)
# ---------------------------------------------------------------------------

def _generer_reference_synthetique(ages: np.ndarray, annees: np.ndarray,
                                    a: float = -9.0, b: float = 0.09,
                                    derive_annuelle: float = -0.01) -> TableReference:
    """Construit une table de référence synthétique plausible : logit(q_ref)
    affine en âge à l'année de base, puis amélioration continue (dérive
    négative constante) d'une année sur l'autre — uniquement à des fins de
    démonstration du script (aucune donnée réelle du mémoire, cf. consigne)."""
    annee_base = annees.min()
    q_base = expit(a + b * ages)
    matrice = np.empty((len(ages), len(annees)))
    for j, annee in enumerate(annees):
        matrice[:, j] = q_base * (1.0 + derive_annuelle) ** (annee - annee_base)
    return TableReference(ages=ages, annees=annees, q=np.clip(matrice, 1e-6, 1 - 1e-6))


def _generer_donnees_synthetiques(seed: int = 0) -> tuple[DonneesPortefeuille, TableReference]:
    """Génère un portefeuille synthétique et sa référence associée, pour la
    démonstration en ligne de commande (`python -m model.main_model_mortality`).
    """
    rng = np.random.default_rng(seed)
    ages_obs = np.arange(40, 86)
    annees_obs = np.arange(2007, 2012)

    reference = _generer_reference_synthetique(np.arange(30, 131), np.arange(2007, 2061))
    q_ref_obs = reference.sous_plage(ages_obs, annees_obs)

    smr_vrai = 0.92
    q_vrai = smr_vrai * q_ref_obs
    L = np.full((len(ages_obs), len(annees_obs)), 20_000.0)
    D = rng.binomial(L.astype(int), q_vrai).astype(float)

    donnees = DonneesPortefeuille(sexe="M", ages=ages_obs, annees=annees_obs, D=D, E=L)
    return donnees, reference


def _resumer_resultats(resultats: dict) -> str:
    lignes = [
        f"SMR estimé            : {resultats['smr']['parametre']:.4f}",
        f"Logit (alpha, beta)   : ({resultats['logit']['alpha']:.4f}, {resultats['logit']['beta']:.4f})",
        f"Derive (p, lambda)    : ({resultats['derive']['p']}, {resultats['derive']['lambda']})",
        "",
        "Tests de validation (fenêtre de positionnement) :",
        resultats["tests_validation"].to_string(),
        "",
        f"Table longue : {len(resultats['table_longue'])} lignes "
        f"({resultats['table_longue']['methode'].nunique()} méthodes)",
    ]
    return "\n".join(lignes)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Exécute la pipeline complète de construction des tables "
                    "de mortalité prospectives par ajustement (SMR, Logit, Dérive)."
    )
    parser.add_argument("--sortie", type=Path, default=None,
                        help="Chemin du fichier CSV où écrire la table longue résultante.")
    parser.add_argument("--erreur-estimation", action="store_true",
                        help="Calcule en plus l'erreur d'estimation par Monte-Carlo (étape 14).")
    parser.add_argument("--seed", type=int, default=0,
                        help="Graine aléatoire pour la génération des données synthétiques de démonstration.")
    args = parser.parse_args()

    print("Aucune donnée réelle n'est fournie avec ce dépôt (mémoire confidentiel, "
          "cf. specifications/spec_model.md) : exécution sur un portefeuille "
          "SYNTHÉTIQUE de démonstration.\n")

    donnees, reference = _generer_donnees_synthetiques(seed=args.seed)
    config = ConfigurationPipeline()

    resultats = executer_pipeline_complet(
        donnees, reference, config,
        calculer_erreur_estimation=args.erreur_estimation,
    )

    print(_resumer_resultats(resultats))

    if args.sortie is not None:
        resultats["table_longue"].to_csv(args.sortie, index=False)
        print(f"\nTable longue écrite dans {args.sortie}")


if __name__ == "__main__":
    main()
