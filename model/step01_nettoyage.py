"""
Étape 1 — Nettoyage et retraitements des données individuelles.

Référence : specifications/spec_model.md, section 4, "Étape 1".

Entrées : fichiers individuels (spec section 2.1), au format DataFrame pandas,
un DataFrame par population et par année, ou déjà concaténés.
Sorties : DataFrame individuel nettoyé.

Aucun test unitaire dédié n'est proposé en section 7 pour cette étape (elle
nécessite des données réelles et des règles de gestion qualitatives ; non
couverte par les tests synthétiques T1-T15).
"""
from __future__ import annotations

import pandas as pd

SEXE_VALEURS_VALIDES = (1, 2)
# HYPOTHÈSE: population majoritairement masculine (spec §4 étape 1, point 3) ->
# imputation par défaut au sexe masculin en l'absence d'information, conforme
# au choix documenté dans le mémoire pour les valeurs aberrantes de sexe.
SEXE_PAR_DEFAUT = 1

AGE_MIN_ACTIFS, AGE_MAX_ACTIFS = 15, 70
AGE_MIN_ALLOCATAIRES, AGE_MAX_ALLOCATAIRES = 50, 110


def concatener_fichiers_annuels(fichiers: list[pd.DataFrame]) -> pd.DataFrame:
    """Concatène les fichiers annuels d'une population (spec étape 1, point 1)."""
    return pd.concat(fichiers, ignore_index=True)


def fusionner_droits_mixtes(retraites_directs: pd.DataFrame, reversataires: pd.DataFrame,
                             cle_id: str = "id") -> pd.DataFrame:
    """Fusionne retraités directs et réversataires : une seule observation par
    individu à droits mixtes (spec étape 1, point 1 ; spec §2.1 allocataires).

    HYPOTHÈSE: en cas de droits mixtes (même identifiant présent dans les deux
    populations), on conserve l'observation des retraités directs (droit
    personnel), conformément à la description des fichiers de réversibilité en
    §2.1 de la spec ("la catégorie est en priorité celle du droit personnel").
    """
    combine = pd.concat([retraites_directs, reversataires], ignore_index=True)
    combine = combine.sort_values(cle_id).drop_duplicates(subset=[cle_id], keep="first")
    return combine.reset_index(drop=True)


def supprimer_doublons_exacts(df: pd.DataFrame) -> pd.DataFrame:
    """Supprime les doublons exacts (lignes identiques) — spec étape 1, point 2."""
    return df.drop_duplicates().reset_index(drop=True)


def corriger_sexe(df: pd.DataFrame, colonne_sexe: str = "sexe") -> pd.DataFrame:
    """Sexe hors {1,2} ou manquant -> imputé à 1 (spec étape 1, point 3)."""
    df = df.copy()
    masque_invalide = ~df[colonne_sexe].isin(SEXE_VALEURS_VALIDES)
    df.loc[masque_invalide, colonne_sexe] = SEXE_PAR_DEFAUT
    return df


def signaler_ages_aberrants(df: pd.DataFrame, population: str,
                             colonne_age: str = "age") -> pd.Series:
    """Signale (sans filtrer) les âges hors plage plausible (spec étape 1,
    point 4) : le mémoire retient des taux d'anomalie < 0,001 % qui sont
    corrigés, pas supprimés — cette fonction se contente de les identifier.

    population : "actifs" ou "allocataires".
    Retourne un masque booléen des lignes aberrantes.
    """
    if population == "actifs":
        age_min, age_max = AGE_MIN_ACTIFS, AGE_MAX_ACTIFS
    elif population == "allocataires":
        age_min, age_max = AGE_MIN_ALLOCATAIRES, AGE_MAX_ALLOCATAIRES
    else:
        raise ValueError(f"population inconnue: {population!r} (attendu 'actifs' ou 'allocataires')")
    return (df[colonne_age] < age_min) | (df[colonne_age] > age_max)


def corriger_incoherences_sexe_inter_annuelles(df: pd.DataFrame, cle_id: str = "id",
                                                colonne_annee: str = "annee_observation",
                                                colonne_sexe: str = "sexe") -> pd.DataFrame:
    """Détecte les changements de sexe d'une année sur l'autre pour un même
    individu et retient le sexe masculin (spec étape 1, point 5).

    HYPOTHÈSE: la reconstitution de la date de naissance "à l'aide des
    informations de troncature et censure" (texte du mémoire) n'est pas
    formalisée algébriquement dans la spec (processus qualitatif, non réductible
    à une formule univoque) ; elle n'est donc pas implémentée ici. Seule la
    correction de sexe, seule règle univoque donnée par la spec, est appliquée.
    """
    df = df.sort_values([cle_id, colonne_annee]).copy()
    a_change_sexe = df.groupby(cle_id)[colonne_sexe].transform("nunique") > 1
    df.loc[a_change_sexe, colonne_sexe] = SEXE_PAR_DEFAUT
    return df.reset_index(drop=True)


def verifier_transitions_etat(df: pd.DataFrame, ordre_statuts: dict,
                               cle_id: str = "id",
                               colonne_annee: str = "annee_observation",
                               colonne_statut: str = "statut") -> pd.Series:
    """Vérifie qu'aucun individu ne recule dans l'échelle d'états au cours du
    temps (spec étape 1, point 6, ex : pas de retour en activité après décès ou
    retraite).

    ordre_statuts : dict associant à chaque code de statut un rang croissant
    (ex : {"cotisant": 0, "retraite": 1, "deces": 2}).
    Retourne un masque booléen indexé par identifiant, True si une anomalie est
    détectée (rang qui diminue d'une année sur l'autre). Les anomalies sont
    seulement signalées, pas corrigées (spec : "vérifier que l'enchaînement des
    états a bien été suivi").
    """
    resultats = {}
    for identifiant, groupe in df.sort_values(colonne_annee).groupby(cle_id):
        rangs = groupe[colonne_statut].map(ordre_statuts)
        resultats[identifiant] = bool((rangs.diff().dropna() < 0).any())
    return pd.Series(resultats, name="anomalie_transition")
