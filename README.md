# Model Mortality Fable

**Implémentation Python, assistée par IA, d'un modèle de construction de
tables de mortalité issu d'un mémoire actuariel — de l'extraction de la
spécification technique depuis le PDF source jusqu'au code testé et
documenté.**

Ce dépôt est avant tout une **démonstration méthodologique** : montrer, sur un
cas réel et non trivial (un mémoire d'actuariat de 118 pages), comment un
assistant IA (Claude, via Claude Code) peut être utilisé de façon rigoureuse
pour transformer un document scientifique en spécification technique
formelle, puis en implémentation Python testée — sans halluciner de résultats
numériques, sans deviner silencieusement les points ambigus, et en traçant
explicitement chaque décision d'interprétation.

Le modèle lui-même est un cas d'usage classique en assurance/retraite :
construire une table de mortalité prospective Best Estimate pour un
portefeuille dont les données ne sont pas assez profondes pour une
estimation endogène, en la positionnant par rapport à une table de référence
externe (méthodes SMR, Logit, Dérive).

---

## Sommaire

- [Pourquoi ce dépôt](#pourquoi-ce-dépôt)
- [Démarrage rapide](#démarrage-rapide)
- [Structure du dépôt](#structure-du-dépôt)
- [Le modèle en bref](#le-modèle-en-bref)
- [La méthodologie IA utilisée](#la-méthodologie-ia-utilisée)
- [Tests et qualité](#tests-et-qualité)
- [Limites connues](#limites-connues)
- [Évolutions futures](#évolutions-futures--contribuer)
- [Source et crédits](#source-et-crédits)
- [Licence](#licence)

---

## Pourquoi ce dépôt

La plupart des démonstrations "IA + code" portent sur des tâches où le
critère de succès est binaire (le code tourne / ne tourne pas). Ici, le défi
est différent : le document source est **ambigu par endroits** (formules
imprimées avec des coquilles, notations incohérentes, étapes décrites
qualitativement sans formalisation complète). L'enjeu n'était donc pas
seulement "coder le modèle", mais :

1. **Séparer strictement la lecture du document de la production de
   résultats** — l'IA n'a jamais eu pour consigne de reproduire les chiffres
   du mémoire, seulement sa logique de calcul.
2. **Documenter chaque endroit où le document source ne suffit pas** à
   déterminer un choix d'implémentation univoque, plutôt que de trancher
   silencieusement (19 points de ce type sont recensés et justifiés dans
   [`specifications/spec_model.md`](specifications/spec_model.md), section 6).
3. **Vérifier empiriquement** les décisions prises, y compris quand cela
   révèle des propriétés surprenantes du modèle lui-même (voir le
   [biais structurel de la méthode SMR](#limites-connues) découvert pendant
   les tests, et non anticipé dans la spécification initiale).

Le résultat est un dépôt entièrement composé de **code et de données
synthétiques** — aucune donnée réelle ni aucun résultat chiffré du mémoire
original n'y figure (le mémoire source est public, voir
[Source et crédits](#source-et-crédits), mais les données individuelles
sous-jacentes restent confidentielles et n'ont jamais été fournies à l'IA).

---

## Démarrage rapide

```bash
git clone <url-de-ce-depot>
cd model_mortality_fable

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Lance la pipeline complète sur un portefeuille synthétique de démonstration
python -m model.main_model_mortality

# Vérifie l'implémentation (39 tests unitaires, données synthétiques)
python -m pytest model/tests/ -q
```

Pour l'utiliser avec vos propres données, exporter la table en CSV, ou
comprendre chaque paramètre du modèle : voir le
**[guide utilisateur complet](guide/user_guide.md)**, qui couvre en détail
l'API, le fonctionnement étape par étape, et les recettes pratiques.

---

## Structure du dépôt

```
model_mortality_fable/
├── README.md                        # ce document
├── requirements.txt                 # numpy, scipy, pandas, pytest
│
├── memoire_source/                  # le mémoire PDF source + son lien public
│
├── specifications/                  # spécification technique du modèle
│   ├── spec_model.md                #   → formules, hypothèses, zones d'ombre (section 6)
│   └── spec_model_donnees_parametres.yaml  # → annexe données/paramètres, machine-readable
│
├── model/                           # l'implémentation Python
│   ├── common.py                    #   conversions q <-> phi (hypothèse commune)
│   ├── step01_nettoyage.py          #   étape 1 : nettoyage des données individuelles
│   ├── step02_agregation.py         #   étape 2 : agrégation en comptages (âge, année)
│   ├── step03_exposition.py         #   étape 3 : exposition au risque
│   ├── step04_taux_bruts.py         #   étape 4 : taux bruts (estimateur de Hoem)
│   ├── step05_whittaker_henderson.py#   étape 5 : lissage Whittaker-Henderson (diagnostic)
│   ├── step06_backtesting.py        #   étape 6 : backtesting / choix de la référence
│   ├── step07_smr.py                #   étape 7 : méthode SMR
│   ├── step08_logit.py              #   étape 8 : méthode Logit (modèle de Brass)
│   ├── step09_derive.py             #   étape 9 : méthode Dérive (Loess + dérives)
│   ├── step10_fermeture.py          #   étape 10 : fermeture de table (Denuit-Goderniaux)
│   ├── step11_tests_validation.py   #   étape 11 : tests statistiques + table de survie
│   ├── step12_derive_longevite.py   #   étape 12 : coefficients d'amélioration
│   ├── step13_suivi_dynamique.py    #   étape 13 : suivi annuel de l'ajustement
│   ├── step14_erreur_estimation.py  #   étape 14 : erreur d'estimation (Monte-Carlo)
│   ├── main_model_mortality.py      #   orchestrateur : point d'entrée exécutable
│   └── tests/                       #   39 tests pytest, données 100% synthétiques
│
├── guide/
│   └── user_guide.md                # guide utilisateur détaillé (API, recettes, limites)
│
└── _prompts/                        # les prompts exacts utilisés à chaque étape du workflow IA
    ├── 01_Extraction_Specs_Fable.md
    ├── 02_Implementation_Sonnet.md
    └── 03_Verification.md
```

Chaque module de `model/` porte le nom et le numéro de l'étape correspondante
dans `specifications/spec_model.md`, section 4 — la traçabilité entre la
spécification et le code est volontaire et systématique.

---

## Le modèle en bref

Construction d'une table de mortalité prospective par sexe, en positionnant
les taux bruts observés sur un portefeuille par rapport à une table de
référence externe déjà prospective, selon trois méthodes comparées :

| Méthode | Principe |
|---|---|
| **SMR** | coefficient multiplicatif unique `q̂ = SMR × q_ref` |
| **Logit** | relation affine entre logits `logit(q̂) = α·logit(q_ref) + β` |
| **Dérive** | lissage non paramétrique (Loess) des données, puis application des tendances de la référence |

Les trois tables sont ensuite fermées aux grands âges (Denuit-Goderniaux),
testées statistiquement (χ², R², MAPE, déviance, tests de signes/runs, test
du SMR de Byar) et enrichies d'indicateurs de longévité et d'incertitude
d'estimation (Monte-Carlo).

**Détails complets** : contexte métier, hypothèses, formules, limites → voir
[`specifications/spec_model.md`](specifications/spec_model.md) (la
spécification, exhaustive) et [`guide/user_guide.md`](guide/user_guide.md)
(comment s'en servir).

---

## La méthodologie IA utilisée

Ce dépôt a été produit en trois passes distinctes, chacune avec un prompt
dédié conservé tel quel dans [`_prompts/`](_prompts/) pour une transparence
totale sur ce qui a été demandé à l'IA à chaque étape :

### 1. Extraction de la spécification technique
[`_prompts/01_Extraction_Specs_Fable.md`](_prompts/01_Extraction_Specs_Fable.md)

Le modèle lit le PDF du mémoire et produit **uniquement** une spécification
technique du modèle (formules, structures de données, paramètres) — avec
consigne explicite de **ne pas** reproduire les résultats numériques du
document, et de lister séparément tout point ambigu plutôt que de le trancher
silencieusement. Résultat :
[`specifications/spec_model.md`](specifications/spec_model.md) et son annexe
[`specifications/spec_model_donnees_parametres.yaml`](specifications/spec_model_donnees_parametres.yaml).

### 2. Implémentation
[`_prompts/02_Implementation_Sonnet.md`](_prompts/02_Implementation_Sonnet.md)

À partir de la seule spécification produite à l'étape 1 (pas d'accès renvoyé
au PDF ni au dataset original), un second passage implémente le modèle en
Python : un module par étape de calcul, les noms de variables de la
spécification conservés pour la traçabilité, et un commentaire `# HYPOTHÈSE:`
explicite à chaque endroit du code où une zone d'ombre de la spécification a
dû être tranchée — avec la décision la plus standard/conservatrice pour ce
type de modèle actuariel. Résultat : `model/step01_*.py` à
`model/step14_*.py`, `model/tests/` (tests unitaires sur données
synthétiques dérivées des propriétés mathématiques de chaque méthode), puis
`model/main_model_mortality.py` (orchestration bout en bout) et
`guide/user_guide.md`.

### 3. Vérification
[`_prompts/03_Verification.md`](_prompts/03_Verification.md)

Le prompt prévu pour cette étape demande une relecture indépendante de
l'implémentation contre la spécification (formules, cas particuliers,
structures d'entrée/sortie, hypothèses bien signalées, tests couvrant
chaque étape critique). **Dans la pratique de ce dépôt**, la vérification
s'est faite en continu pendant l'implémentation plutôt que dans une passe
séparée : chaque module a été testé immédiatement après son écriture, et les
écarts constatés ont été corrigés sur-le-champ. C'est cette vérification
empirique qui a par exemple révélé le
[biais structurel de la méthode SMR](#limites-connues) — une propriété du
modèle non anticipée dans la spécification et découverte uniquement en
confrontant l'implémentation à des données synthétiques à mortalité connue.
Le prompt reste disponible pour qui souhaite lancer cette relecture comme un
passage véritablement indépendant, dans une conversation IA neuve, sans le
contexte de l'implémentation.

---

## Tests et qualité

```bash
python -m pytest model/tests/ -q        # suite complète (39 tests)
python -m pytest model/tests/ -v        # détail par test
```

Chaque test vérifie une propriété mathématique connue d'une étape du modèle
(valeur calculée à la main, cas limite, invariance) sur des données
synthétiques inventées — jamais sur des données ou résultats issus du
mémoire. Un test d'intégration construit un portefeuille synthétique à
mortalité vraie connue et vérifie que les trois méthodes la retrouvent (aux
limites structurelles près, documentées ci-dessous).

---

## Limites connues

- **Biais structurel de la méthode SMR** : le SMR est estimé via une
  approximation de Poisson sur les *forces* de mortalité de la référence,
  puis appliqué multiplicativement aux *probabilités* — dès que la mortalité
  de référence n'est pas négligeable, cela introduit un biais systématique à
  la baisse (jusqu'à 5-8 points observés en test). Ce n'est pas un défaut
  d'implémentation mais une limite de la méthode elle-même, déjà relevée
  dans le mémoire source.
- **19 zones d'ombre du mémoire source**, chacune tranchée par une hypothèse
  documentée et justifiée (`# HYPOTHÈSE:` dans le code, détail dans
  `spec_model.md` section 6) — inversion apparente de paramètres, critères
  d'estimation incohérents entre le texte et les formules imprimées, formules
  de tests statistiques non standard, etc.
- **Fermeture de table ancrée sur un seul point** (85 ans) : toute
  instabilité locale à cet âge se propage à toute la queue de la table.
- **Aucune donnée réelle incluse** : toute démonstration s'appuie sur des
  données synthétiques clairement identifiées comme telles dans le code.

Détail complet, avec justification de chaque décision d'implémentation :
[`guide/user_guide.md`](guide/user_guide.md), section "Limites connues", et
[`specifications/spec_model.md`](specifications/spec_model.md), section 6.

---

## Évolutions futures / Contribuer

Pistes non implémentées à ce stade (détaillées dans
[`guide/user_guide.md`](guide/user_guide.md), section 10) :

- Connecteurs d'ingestion de données réelles avec contrôles qualité automatisés
- Tables de survie générationnelles (diagonales) en plus des tables périodiques
- Combinaison des sources d'incertitude (étape 14) en une bande de confiance unique
- Correction (ou documentation renforcée) du biais structurel de la méthode SMR
- Branchement de la méthode de fermeture alternative de Coale-Kisker (déjà
  codée en annexe, non exposée dans l'orchestrateur)
- Parallélisation de la boucle Monte-Carlo de l'étape 14
- Visualisations (surfaces de mortalité, résidus, comparaison des méthodes)
- CLI enrichie (chargement de fichiers réels, sélection de la méthode en sortie)

Les contributions sont bienvenues : toute proposition doit rester fidèle à
`specifications/spec_model.md` (ou proposer explicitement de faire évoluer la
spécification en parallèle du code) et s'accompagner de tests sur données
synthétiques, dans l'esprit de ce qui existe déjà dans `model/tests/`.

---

## Source et crédits

Le modèle implémenté ici est celui décrit dans le mémoire d'actuariat public
de **Salomon Wertel** (DUAS Strasbourg / Institut des Actuaires, 2015),
*« Construction de tables de mortalité par ajustements dans le cadre d'un
régime de retraite en points »*, disponible sur le site des Ressources
Actuarielles (lien conservé dans [`memoire_source/source.txt`](memoire_source/source.txt)).

Ce dépôt est une **implémentation indépendante** à but pédagogique et
démonstratif, produite par relecture du document public ; il n'est affilié ni
à l'auteur du mémoire, ni à l'entreprise citée dans ce dernier. Aucune donnée
individuelle réelle du régime étudié n'a été utilisée ni n'est reproduite ici
— seules la méthodologie et les formules publiques du mémoire ont servi de
base à la spécification technique.

---

## Licence

Aucune licence n'a encore été choisie pour ce dépôt. En l'état, tous droits
sont réservés par défaut. Avant publication définitive, ajouter un fichier
`LICENSE` à la racine (par exemple MIT, permissive et simple, adaptée à un
usage pédagogique/démonstratif) précisant les conditions de réutilisation du
code.
