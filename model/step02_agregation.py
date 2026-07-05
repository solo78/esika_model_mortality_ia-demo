"""
Étape 2 — Agrégation en comptages par (sexe, âge, année).

Référence : specifications/spec_model.md, section 4, "Étape 2".

Entrées : base individuelle nettoyée (issue de l'étape 1), avec au moins les
colonnes âge (âge atteint au 01/01 de l'année, cf. §4 étape 2), année
d'observation, et un indicateur de décès dans l'année.
Sorties : n[x,t], D[x,t] (effectifs présents en début d'année et décès dans
l'année), sous forme de pandas Series indexées par MultiIndex (age, annee).

c[x,t] et tr[x,t] (censures, troncatures) ne sont, selon la spec (§2.2), pas
nécessairement disponibles ; ils ne sont donc pas calculés directement ici. La
relation de chaînage ci-dessous permet de vérifier la cohérence des n[x,t] et
de retrouver la quantité (tr - c) nécessaire à l'étape 3, sans requérir c et tr
séparément.

Aucun test unitaire dédié n'est proposé en section 7 pour cette étape.
"""
from __future__ import annotations

import pandas as pd


def agreger_effectifs_et_deces(df_individus: pd.DataFrame,
                                colonne_age: str = "age",
                                colonne_annee: str = "annee_observation",
                                colonne_deces: str = "deces_dans_annee"
                                ) -> tuple[pd.Series, pd.Series]:
    """Agrège les effectifs présents n[x,t] et les décès D[x,t] à partir de la
    base individuelle (spec étape 2).

    colonne_deces : indicateur booléen, True si l'individu est décédé au cours
    de l'année d'observation (à construire en amont à partir de date_deces et
    annee_observation, cf. spec §2.1).
    """
    n = df_individus.groupby([colonne_age, colonne_annee]).size()
    n.index.set_names(["age", "annee"], inplace=True)

    D = df_individus[df_individus[colonne_deces]].groupby([colonne_age, colonne_annee]).size()
    D.index.set_names(["age", "annee"], inplace=True)
    D = D.reindex(n.index, fill_value=0)

    return n.astype(float), D.astype(float)


def verifier_relation_chainage(n: pd.Series, D: pd.Series) -> pd.Series:
    """Relation de chaînage (contrôle de cohérence, spec étape 2) :

        n_x^t = n_x^{t-1} - d_x^{t-1} - c_x^{t-1} + tr_x^{t-1}

    soit, en isolant (tr - c) à l'année t :

        (tr_x^t - c_x^t) = n_x^{t+1} - n_x^t + d_x^t

    Retourne, pour chaque âge x et année t, la quantité implicite
    (tr_x^t - c_x^t), directement utilisable par l'estimateur actuariel de
    l'exposition (étape 3), sans nécessiter c et tr séparément.
    """
    ages = sorted(set(n.index.get_level_values("age")))
    annees = sorted(set(n.index.get_level_values("annee")))
    resultat = {}
    for age in ages:
        for annee in annees:
            annee_suivante = annee + 1
            if (age, annee) in n.index and (age, annee_suivante) in n.index:
                n_t = n.loc[(age, annee)]
                n_t1 = n.loc[(age, annee_suivante)]
                d_t = D.get((age, annee), 0.0)
                resultat[(age, annee)] = n_t1 - n_t + d_t
    serie = pd.Series(resultat, dtype=float)
    serie.index = pd.MultiIndex.from_tuples(serie.index, names=["age", "annee"])
    return serie


def concatener_populations(n_actifs: pd.Series, n_allocataires: pd.Series,
                            D_actifs: pd.Series, D_allocataires: pd.Series
                            ) -> tuple[pd.Series, pd.Series]:
    """Concatène actifs cotisants et allocataires avant le calcul des taux, afin
    que la surface d'exposition couvre tous les âges (spec étape 2, dernier
    point).
    """
    n = n_actifs.add(n_allocataires, fill_value=0.0)
    D = D_actifs.add(D_allocataires, fill_value=0.0)
    return n, D
