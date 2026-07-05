"""Implémentation Python du modèle décrit dans specifications/spec_model.md.

Construction de tables de mortalité prospectives par ajustement (méthodes
SMR, Logit, Dérive) à une table de référence externe.

Un module par étape de calcul de la section 4 de la spécification :
    common                       -- conversions et fonctions communes (hypothèse H1)
    step01_nettoyage              -- Étape 1
    step02_agregation              -- Étape 2
    step03_exposition              -- Étape 3
    step04_taux_bruts              -- Étape 4
    step05_whittaker_henderson     -- Étape 5
    step06_backtesting             -- Étape 6
    step07_smr                     -- Étape 7 (méthode 1 : SMR)
    step08_logit                   -- Étape 8 (méthode 2 : Logit)
    step09_derive                  -- Étape 9 (méthode 3 : Dérive)
    step10_fermeture               -- Étape 10
    step11_tests_validation        -- Étape 11
    step12_derive_longevite        -- Étape 12
    step13_suivi_dynamique         -- Étape 13
    step14_erreur_estimation       -- Étape 14

L'étape 15 (impact portefeuille) est explicitement hors périmètre (spec
section 4, étape 15 : "hors cœur du modèle").
"""
