# Guide utilisateur — Modèle de construction de tables de mortalité par ajustement

> Implémentation Python du modèle décrit dans le mémoire actuariel de S. Wertel
> (DUAS Strasbourg, 2015) et formalisé dans
> [`specifications/spec_model.md`](../specifications/spec_model.md). Ce guide
> explique ce que fait le modèle, comment l'utiliser en pratique, et ses
> limites connues.

---

## 1. Vue d'ensemble

Le modèle construit des **tables de mortalité prospectives Best Estimate**,
par sexe, pour un portefeuille (régime de retraite, contrat d'assurance...)
dont les données observées ne sont pas assez profondes pour bâtir une table
endogène. Plutôt que d'estimer une loi de mortalité directement à partir des
données du portefeuille, on **positionne** les taux bruts observés par
rapport à une **table de référence externe** déjà prospective (ex. table de
place type "IA 2013", INSEE 2007-2060...), selon trois méthodes concurrentes :

| Méthode | Principe | Paramètres |
|---|---|---|
| **SMR** | coefficient multiplicatif unique : `q̂ = SMR × q_ref` | 1 (SMR) |
| **Logit** | relation affine entre logits : `logit(q̂) = α·logit(q_ref) + β` | 2 (α, β) |
| **Dérive** | lissage non paramétrique (Loess) des données, puis application des dérives (tendances) de la référence | non paramétrique (p, λ calibrés) |

Les trois tables sont ensuite **fermées** aux grands âges (au-delà de 85 ans,
faute de données fiables), **testées** statistiquement contre les
observations passées, et enrichies d'indicateurs de longévité et
d'incertitude d'estimation.

Le code source fait précisément et exclusivement ce que décrit
`specifications/spec_model.md` (formules, hypothèses, paramètres). Ce guide
n'y ajoute rien de nouveau ; il explique comment s'en servir.

---

## 2. Quick start (5 minutes)

### 2.1 Installer l'environnement

```bash
cd model_mortality_fable
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2.2 Lancer la démo intégrée

Le script principal embarque un générateur de portefeuille **synthétique**
(aucune donnée réelle du mémoire n'est fournie ni utilisée) qui permet de voir
la pipeline tourner de bout en bout immédiatement :

```bash
python -m model.main_model_mortality
```

Sortie attendue (extrait) :

```
SMR estimé            : 0.8695
Logit (alpha, beta)   : (0.9941, -0.1036)
Derive (p, lambda)    : (2, 39)

Tests de validation (fenêtre de positionnement) :
                chi2        R2      MAPE     deviance  SMR_test  ...
methode
SMR       511.746990  0.997755  0.004979   468.612278  1.008319  ...
Logit    1389.938802  0.985948  0.005710  1218.983329  0.946677  ...
Derive   1118.480399  0.987851  0.000749   968.448214  0.946787  ...

Table longue : 15822 lignes (3 méthodes)
```

Pour exporter la table longue en CSV et ajouter la quantification de
l'incertitude d'estimation (Monte-Carlo) :

```bash
python -m model.main_model_mortality --sortie ma_table.csv --erreur-estimation
```

### 2.3 Utiliser vos propres données

```python
import numpy as np
from model.main_model_mortality import (
    DonneesPortefeuille, TableReference, ConfigurationPipeline,
    executer_pipeline_complet,
)

# 1. Vos données agrégées (spec section 2.2) : décès D et exposition E,
#    matrices (n_ages x n_annees), alignées sur les mêmes axes ages/annees.
ages = np.arange(40, 86)          # 40 à 85 ans
annees = np.arange(2007, 2012)     # 2007 à 2011
D = ...   # np.ndarray, forme (46, 5) — décès observés
E = ...   # np.ndarray, forme (46, 5) — exposition au risque (étape 3)

donnees = DonneesPortefeuille(sexe="M", ages=ages, annees=annees, D=D, E=E)

# 2. La table de référence externe (spec section 2.3), sur sa pleine étendue.
ages_ref = np.arange(30, 131)
annees_ref = np.arange(2007, 2061)
q_ref = ...  # np.ndarray, forme (101, 54) — table de place déjà connue

reference = TableReference(ages=ages_ref, annees=annees_ref, q=q_ref)

# 3. Exécution (paramètres par défaut du mémoire, cf. section 7 ci-dessous)
resultats = executer_pipeline_complet(donnees, reference, ConfigurationPipeline())

table_longue = resultats["table_longue"]      # DataFrame final
tests = resultats["tests_validation"]          # comparaison des 3 méthodes
table_longue.to_csv("ma_table_de_mortalite.csv", index=False)
```

Si vous partez de **données individuelles brutes** (un enregistrement par
personne et par année, spec §2.1) plutôt que de matrices déjà agrégées,
utilisez d'abord `preparer_donnees_depuis_individus` (voir section 6.1).

### 2.4 Vérifier que tout fonctionne

```bash
python -m pytest model/tests/ -q
```

Doit afficher `39 passed`. Ces tests utilisent exclusivement des données
synthétiques (aucune donnée du mémoire) et vérifient chaque formule
indépendamment (voir section 8).

---

## 3. Architecture du projet

```
model_mortality_fable/
├── specifications/
│   ├── spec_model.md                       # spécification du modèle (source de vérité)
│   └── spec_model_donnees_parametres.yaml  # annexe : données & paramètres en YAML
├── model/
│   ├── common.py                    # conversions q <-> phi, logit/expit (hypothèse H1)
│   ├── step01_nettoyage.py          # étape 1 : nettoyage des données individuelles
│   ├── step02_agregation.py         # étape 2 : agrégation en comptages (age, annee)
│   ├── step03_exposition.py         # étape 3 : exposition au risque (estimateur actuariel)
│   ├── step04_taux_bruts.py         # étape 4 : taux bruts (estimateur de Hoem)
│   ├── step05_whittaker_henderson.py# étape 5 : lissage Whittaker-Henderson (diagnostic)
│   ├── step06_backtesting.py        # étape 6 : backtesting / choix de la référence
│   ├── step07_smr.py                # étape 7 : méthode SMR
│   ├── step08_logit.py              # étape 8 : méthode Logit (modèle de Brass)
│   ├── step09_derive.py             # étape 9 : méthode Dérive (Loess + dérives)
│   ├── step10_fermeture.py          # étape 10 : fermeture de table (Denuit-Goderniaux)
│   ├── step11_tests_validation.py   # étape 11 : tests statistiques + table de survie
│   ├── step12_derive_longevite.py   # étape 12 : coefficients d'amélioration
│   ├── step13_suivi_dynamique.py    # étape 13 : suivi annuel de l'ajustement
│   ├── step14_erreur_estimation.py  # étape 14 : erreur d'estimation (Monte-Carlo)
│   ├── main_model_mortality.py      # ORCHESTRATION : point d'entrée principal
│   └── tests/                       # 39 tests unitaires (pytest), données synthétiques
├── conftest.py, pytest.ini, requirements.txt
└── guide/user_guide.md              # ce document
```

**Principe directeur** : un module = une étape de calcul de la spec. Les noms
de fonctions et de variables suivent ceux de la spec pour rester traçables
(`q_x`, `phi_x`, `SMR`, `alpha`/`beta`, `p`/`lambda`...).

---

## 4. Fonctionnement étape par étape

Voici ce que fait réellement `executer_pipeline_complet()`, dans l'ordre.

### Étape 3-4 — Taux bruts
`taux_brut_hoem(D, E)` calcule `q̂ = D/E` sur **toute** la plage de données
fournie (pas seulement la fenêtre de positionnement). C'est la première
lecture de la mortalité du portefeuille, sans aucun ajustement.

### Étape 5 — Lissage Whittaker-Henderson (diagnostic)
Pour chaque année d'observation, un lissage non paramétrique
(`whittaker_henderson_1d`) est calculé à titre de **diagnostic** — il permet
d'analyser la mortalité passée (allure de la courbe, comparaison à la
référence) mais **ne conditionne pas** la construction des tables finales. Le
paramètre `h` (arbitrage fidélité/régularité) est fixé par défaut à la valeur
du mémoire (`h=6`, `z=1`) ; à recalibrer pour un autre portefeuille via
`step05_whittaker_henderson.choisir_h`.

### Restriction à la fenêtre de positionnement
Les trois méthodes d'ajustement ne sont calibrées que sur la **plage
d'observation fiable** (`age_min/max_positionnement`, `annee_min/max_positionnement`
— par défaut 40-85 ans, 2007-2011, cf. mémoire). Au-delà, les données sont
jugées trop peu profondes (fluctuations d'échantillonnage).

### Étape 7 — Méthode SMR
Un coefficient unique `SMR = Σ décès observés / Σ décès attendus sous la
référence` est estimé sur la fenêtre, puis appliqué multiplicativement
(`q̂_x(t) = SMR × q_ref_x(t)`) sur **toute** la plage de la référence
(30-130 ans, 2007-2060).

### Étape 8 — Méthode Logit
Une régression pondérée (par l'exposition) est estimée entre les logits des
taux observés et ceux de la référence, donnant `(α, β)`. La table complète
est reconstruite par `expit(α·logit(q_ref) + β)`.

### Étape 9 — Méthode Dérive
1. Les données de la fenêtre sont agrégées en une "table du moment" (somme
   des décès et de l'exposition sur toutes les années de la fenêtre, par
   âge).
2. Cette table est lissée par régression locale pondérée (Loess, noyau
   d'Epanechnikov) sur les forces de mortalité, avec un degré de polynôme `p`
   et une fenêtre `λ` sélectionnés automatiquement par minimisation de l'AIC
   (sauf si vous les fixez explicitement dans `ConfigurationPipeline`).
3. La table lissée (année de base = première année de la fenêtre) est ensuite
   **projetée** dans le temps en lui appliquant les dérives (tendances
   année/année) des forces de mortalité de la table de référence.

*Contrairement à SMR/Logit, la méthode Dérive ne produit de valeurs qu'à
partir de l'âge minimal observé (40 ans par défaut) — elle n'extrapole pas
en-dessous (choix documenté dans le code, voir section 7).*

### Étape 10 — Fermeture de table
Au-delà de `age_fermeture` (85 ans par défaut), les trois tables sont
**remplacées** par la formule de Denuit-Goderniaux, ancrée sur la valeur à 85
ans et contrainte à valoir 1 à `age_max_table` (130 ans) avec une tangente
nulle. Cette étape s'applique **indifféremment aux trois méthodes**.

### Étape 11 — Tests de validation
Pour chaque méthode, sur la fenêtre de positionnement : χ², R², MAPE,
déviance, test du rapport de vraisemblance implicite, test du SMR (Byar),
test des signes et test des runs. Le tableau `resultats["tests_validation"]`
permet de comparer objectivement les trois méthodes et de choisir celle la
mieux adaptée à **votre** portefeuille (le mémoire retient "Dérive" pour son
propre jeu de données — ce choix n'est pas généralisable, voir section 7).

### Étape 12 — Coefficients d'amélioration
Pour chaque méthode, la dérive de mortalité `(q_{t+1} - q_t)/q_{t+1}` est
calculée entre chaque paire d'années consécutives de la table finale —
utile pour visualiser le rythme d'amélioration de la longévité impliqué par
chaque méthode.

### Étapes hors du flux principal (à appeler séparément)
- **Étape 1-2** (nettoyage/agrégation) : `preparer_donnees_depuis_individus`,
  si vous partez de fichiers individuels bruts plutôt que de matrices déjà
  agrégées.
- **Étape 6** (backtesting) : `executer_backtesting_reference`, pour valider
  a priori le choix de la table de référence sur une année tenue à l'écart
  de l'estimation.
- **Étape 13** (suivi dynamique) : `executer_suivi_dynamique_annuel`, un
  contrôle **récurrent** (à rejouer chaque nouvelle année d'observation) pour
  décider si la table en production doit être recalibrée.
- **Étape 14** (erreur d'estimation Monte-Carlo) : incluse automatiquement si
  vous passez `calculer_erreur_estimation=True` à `executer_pipeline_complet`,
  ou appelable seule via `executer_erreur_estimation`. Coûteuse en temps de
  calcul (1000 à 10000 simulations) ; désactivée par défaut.

---

## 5. Structures de données de l'API

### `DonneesPortefeuille`
```python
DonneesPortefeuille(sexe: str, ages: np.ndarray, annees: np.ndarray,
                     D: np.ndarray, E: np.ndarray)
```
`D` et `E` sont des matrices `(len(ages), len(annees))` : décès et exposition
au risque. **Convention retenue** : `E` sert de mesure d'exposition unique
partout dans le pipeline (y compris là où le mémoire utilise tantôt `L`
tantôt `E` — cf. section 7, point sur la zone d'ombre Z13). Si vous ne
disposez que des effectifs bruts `n_x^t`, calculez `E` en amont avec
`calculer_exposition_portefeuille(L, D)` (L doit avoir une colonne de plus que
D, pour fournir `n_x^{t+1}`).

### `TableReference`
```python
TableReference(ages: np.ndarray, annees: np.ndarray, q: np.ndarray)
```
La table externe (déjà prospective), sur sa pleine étendue. Doit couvrir au
minimum la fenêtre de positionnement et, idéalement, [30;130]×[2007;2060]
pour permettre une projection complète.

### `ConfigurationPipeline`
Regroupe tous les paramètres calibrables (voir section 7 pour le détail de
chacun) :

```python
ConfigurationPipeline(
    z_whittaker=1, h_whittaker=6.0, age_max_chi2_whittaker=85,
    age_min_positionnement=40, age_max_positionnement=85,
    annee_min_positionnement=2007, annee_max_positionnement=2011,
    degre_loess_p=None, fenetre_loess_lambda=None,       # None => auto (AIC)
    candidats_p_loess=(0,1,2,3), candidats_lambda_loess=(11,...,39),
    age_fermeture=85, age_max_table=130,
    seuil_confiance_tests=0.995,
    K_simulations_taux=1000, K_simulations_parametres=10000, alpha_confiance=0.05,
)
```

Les valeurs par défaut reprennent celles calibrées dans le mémoire pour **son
propre** portefeuille — elles doivent être recalibrées pour tout autre jeu de
données (âge de fermeture selon la profondeur des données disponibles,
fenêtre de positionnement selon l'historique dont vous disposez, etc.).

### `executer_pipeline_complet(...)` — sortie
Un dict avec les clés :

| Clé | Contenu |
|---|---|
| `taux_bruts`, `variance_taux_bruts` | q̂ et sa variance, sur toute la plage observée |
| `whittaker_henderson` | dict `{annee: q_lissé}`, diagnostic |
| `smr` | `{parametre, variance, ages, annees, table}` |
| `logit` | `{alpha, beta, ages, annees, table}` |
| `derive` | `{p, lambda, selection_aic, ages, annees, table}` |
| `tests_validation` | DataFrame indexé par méthode (χ², R², MAPE, déviance, tests) |
| `coefficients_amelioration` | dict `{méthode: matrice des dérives}` |
| `table_longue` | **DataFrame final** : colonnes `sexe, methode, age, annee, qx, phi_x, lx` |
| `erreur_estimation` *(optionnel)* | coefficients de variation, dispersion des paramètres Logit |

---

## 6. Recettes pratiques

### 6.1 Partir de données individuelles brutes

```python
import pandas as pd
from model.main_model_mortality import preparer_donnees_depuis_individus, DonneesPortefeuille

# fichiers_par_annee : dict {annee: DataFrame} avec au moins les colonnes
# age, annee_observation, sexe, deces_dans_annee (booléen)
ages, annees, D, E = preparer_donnees_depuis_individus(fichiers_par_annee, sexe="M")
donnees = DonneesPortefeuille(sexe="M", ages=ages, annees=annees, D=D, E=E)
```

### 6.2 Choisir une méthode plutôt que d'exécuter les trois

Le pipeline calcule systématiquement les trois méthodes (c'est tout l'intérêt
de la comparaison de l'étape 11). Pour ne retenir qu'une table finale,
sélectionnez la colonne correspondante après coup :

```python
table_retenue = resultats["table_longue"].query("methode == 'Derive'")
```

Le choix de la méthode doit s'appuyer sur `resultats["tests_validation"]`
(voir section 7 pour les limites de cette comparaison) et non être fixé a
priori.

### 6.3 Fixer p et λ pour la méthode Dérive (éviter le recalcul AIC)

```python
config = ConfigurationPipeline(degre_loess_p=2, fenetre_loess_lambda=33)
```

### 6.4 Suivi annuel en production

```python
from model.main_model_mortality import executer_suivi_dynamique_annuel

resultat = executer_suivi_dynamique_annuel(
    D_annee, E_annee, q_ref_annee,
    historique_smr=np.array([...]),   # SMR_t des années précédentes
    smr_global_precedent=0.87,
    seuil_ecart_global=0.05,
)
# resultat["decision"] ∈ {"conserver", "repositionner"}
```

---

## 7. Points clés de modélisation

- **Hypothèse de force de mortalité constante par morceaux (H1)** : sur
  chaque carré âge×année, `q = 1 - exp(-φ)`. C'est la conversion utilisée
  partout entre probabilités et forces de mortalité (`model/common.py`).
- **Convention E partout, pas de L séparé** : le mémoire mélange parfois
  effectif `L` et exposition `E` selon les formules ; l'implémentation
  retient une convention unique (E) pour éviter toute ambiguïté — à garder en
  tête si vous comparez des résultats intermédiaires à ceux du mémoire
  original.
- **La table de référence est un intrant, pas un résultat du modèle** : ce
  code ne choisit ni ne valide la table externe à utiliser (étape 6,
  `executer_backtesting_reference`, reste à votre charge et nécessite une
  année de données tenue à l'écart de l'estimation).
- **La fenêtre de positionnement doit être fiable** : les trois méthodes sont
  calibrées uniquement sur la plage d'âges/années où l'exposition est
  suffisante. Une fenêtre mal choisie (trop large, données trop faibles)
  dégrade silencieusement la qualité de l'ajustement — vérifiez toujours les
  coefficients de variation (`erreur_estimation`) avant de figer une fenêtre.
- **Sélection automatique de (p, λ) par AIC (méthode Dérive)** : coûteuse en
  calcul (grille candidats_p × candidats_lambda) mais évite un choix manuel
  arbitraire. Fixez-les explicitement si vous connaissez déjà de bonnes
  valeurs pour accélérer l'exécution.
- **La fermeture de table est identique pour les trois méthodes** : elle ne
  dépend que de la valeur à `age_fermeture`, pas de la méthode qui l'a
  produite — un artefact de lissage à cet âge se propage donc à toute la
  queue de la table (85-130 ans).

---

## 8. Limites connues

### Limites structurelles du modèle lui-même
- **Biais structurel de la méthode SMR** : le SMR est estimé via une
  approximation de Poisson sur les *forces de mortalité* de la référence
  (`décès attendus = E·φ_ref`), alors qu'il est ensuite appliqué
  multiplicativement aux *probabilités* (`q̂ = SMR·q_ref`). Dès que la
  mortalité de référence n'est pas négligeable (âges élevés de la fenêtre de
  positionnement), cela introduit un **biais systématique à la baisse** du
  SMR estimé (observé empiriquement : jusqu'à 5-8 points d'écart avec un SMR
  "vrai" simulé à 0,90-0,92). Ce n'est pas un bug d'implémentation mais une
  limite documentée de la méthode elle-même (déjà relevée dans le mémoire,
  section "Limites de la méthode SMR") — **la méthode Logit ne présente pas
  ce biais** et doit lui être préférée si SMR et Logit divergent sensiblement
  dans vos tests de validation.
- **Extrapolation aux grands âges par une seule contrainte** (85 ans) : la
  fermeture de Denuit-Goderniaux ne dépend que d'un point d'ancrage ; toute
  instabilité locale à cet âge (peu d'exposition) se propage à toute la queue
  85-130 ans.
- **Paramètres calibrés une fois pour toutes** : SMR, (α, β), et (p, λ) sont
  estimés sur une fenêtre fixe et appliqués tels quels sur tout l'horizon de
  projection (jusqu'à 2060 dans le mémoire) — aucune réestimation
  automatique dans le temps (c'est précisément le rôle de l'étape 13, à
  rejouer manuellement).
- **Aucune combinaison formelle des sources d'incertitude** : l'étape 14
  quantifie séparément le risque d'échantillonnage sur les taux bruts et sur
  les paramètres du modèle Logit, mais ne les combine pas en une incertitude
  globale sur la table finale.

### Zones d'ombre du mémoire source, tranchées par une hypothèse documentée
La spécification (`spec_model.md`, section 6) recense 19 points où le mémoire
est ambigu ou incomplet ; les plus structurants pour l'utilisateur :
- La formule de reconstruction de la méthode Logit contenait une inversion
  apparente de α et β — la forme cohérente avec la définition du modèle a
  été retenue (`# HYPOTHÈSE` dans `step08_logit.py`).
- Le critère d'estimation des paramètres Logit annoncé dans le mémoire (norme
  L1 sur les taux) est incohérent avec les formules imprimées — des moindres
  carrés pondérés sur les logits ont été retenus (plus standard, cohérent
  avec la définition du modèle de Brass).
- Les degrés de liberté effectifs de l'AIC (méthode Dérive), la formule des
  intervalles de confiance de Byar, la statistique du test des runs et la
  formule de l'entropie contenaient des incohérences typographiques ou de
  convention dans le mémoire — les formes standards de la littérature
  actuarielle/statistique ont systématiquement été retenues, chacune balisée
  par un commentaire `# HYPOTHÈSE:` à l'endroit précis du code.
- **L'extension de la méthode Dérive en-dessous de l'âge minimal observé**
  n'est pas traitée par le mémoire ; par choix conservateur, elle n'est pas
  extrapolée (contrairement à SMR/Logit, qui restent définis sur toute la
  plage de la référence par construction de leurs formules).

Consultez `specifications/spec_model.md` section 6 pour la liste complète et
la justification détaillée de chaque décision.

### Limites d'usage du code
- Aucune donnée réelle du mémoire n'est incluse (confidentialité) : toute
  démonstration s'appuie sur des données synthétiques clairement identifiées
  comme telles.
- Les étapes 1/2 (nettoyage/agrégation de données individuelles) sont
  volontairement minimales : elles couvrent les règles univoques de la spec
  (doublons exacts, sexe hors {1,2}) mais pas les contrôles qualitatifs
  (reconstitution de dates de naissance, cohérence des transitions d'état)
  qui restent à la charge de l'utilisateur selon son propre schéma de
  données.
- Aucune persistance/versionnement des tables produites n'est prévu au-delà
  de l'export CSV simple (`table_longue.to_csv(...)`).

---

## 9. Tests et validation

```bash
python -m pytest model/tests/ -q          # suite complète (39 tests)
python -m pytest model/tests/ -v          # détail par test
python -m pytest model/tests/test_step09_derive.py -q   # une étape en particulier
```

Chaque test correspond à une propriété mathématique connue de la méthode
testée (valeur calculée à la main, cas limite, propriété d'invariance...),
indépendamment de toute donnée réelle. Le test d'intégration
(`test_integration_pipeline.py`) construit un portefeuille synthétique avec
une mortalité vraie connue et vérifie que les trois méthodes la retrouvent
(à la limite structurelle du SMR près, documentée ci-dessus).

---

## 10. Évolutions futures possibles

Idées d'extensions, non implémentées à ce stade :

- **Ingestion de données réelles** : connecteurs pour charger `D`/`E`
  directement depuis des extracts de gestion (Excel, base de données), avec
  contrôles qualité automatisés (au-delà des règles univoques déjà
  couvertes par `step01_nettoyage.py`).
- **Tables de survie générationnelles** : `_construire_table_longue` produit
  aujourd'hui un `lx` **périodique** (par année calendaire fixée) ; une
  option pour produire directement des diagonales générationnelles
  (réutilisant `step11_tests_validation.survivants_generationnels`)
  simplifierait le calcul d'espérances de vie par génération.
- **Combinaison des incertitudes** (étape 14) en une seule bande de confiance
  globale sur la table finale (au lieu de deux quantifications séparées :
  taux bruts et paramètres du modèle), par exemple par simulation jointe.
- **Correction du biais structurel du SMR**, en redéfinissant l'estimateur
  pour qu'il soit cohérent avec la reconstruction multiplicative sur les
  probabilités (au lieu des forces de mortalité) — actuellement documenté
  comme une limite plutôt que corrigé, pour rester fidèle à la méthode telle
  que décrite dans le mémoire source.
- **Réestimation automatique dans le temps** : automatiser le déclenchement
  d'un repositionnement complet (au lieu d'un simple signal
  "conserver"/"repositionner") lorsque `executer_suivi_dynamique_annuel`
  détecte une dérive significative.
- **Autres méthodes de fermeture de table** : `step10_fermeture.py` contient
  déjà les briques de la méthode alternative de Coale-Kisker (annexe du
  mémoire) mais elle n'est pas branchée dans `executer_pipeline_complet` —
  l'exposer comme option de configuration permettrait de comparer les deux
  approches.
- **Parallélisation de l'étape 14** (Monte-Carlo) : la boucle
  âge×année de `executer_erreur_estimation` est actuellement séquentielle ;
  vectoriser ou paralléliser réduirait le temps de calcul pour de grandes
  fenêtres de positionnement.
- **Interface de restitution graphique** : le mémoire s'appuie sur de
  nombreux graphiques (surfaces de mortalité, comparaison des ajustements,
  résidus) qui ne sont pas produits par ce code ; un module de visualisation
  (matplotlib/plotly) faciliterait la comparaison visuelle des méthodes en
  complément du tableau `tests_validation`.
- **API en ligne de commande enrichie** : arguments pour charger des
  fichiers réels (CSV/Excel) en entrée, choisir la méthode retenue en
  sortie, ou lancer uniquement une étape donnée (utile pour du débogage ou
  de l'intégration dans un pipeline de production plus large).
