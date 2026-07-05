# Spécification technique — Construction de tables de mortalité prospectives par ajustement à une table de référence

> Source : mémoire actuariel S. Wertel (DUAS Strasbourg, 2015), « Construction de tables de
> mortalité par ajustements dans le cadre d'un régime de retraite en points ».
> Ce document est une spécification du MODÈLE (formules, logique de calcul, structures de
> données), destinée à une implémentation Python autonome, sans accès au mémoire ni au
> dataset original. Annexe machine-readable : `spec_model_donnees_parametres.yaml`.

---

## 1. Contexte et objectif du modèle

- **Type de modèle** : construction de tables de mortalité d'expérience prospectives
  (Best Estimate, par sexe), par méthode **exogène** : positionnement des taux bruts de
  mortalité du portefeuille sur une table de référence prospective externe. Trois méthodes
  de positionnement concurrentes (SMR, Logit/Brass, Dérive/Loess), comparées par une
  batterie de tests statistiques, avec fermeture de table aux grands âges
  (Denuit-Goderniaux), suivi dynamique de l'ajustement dans le temps, et quantification de
  l'erreur d'estimation par Monte-Carlo.
- **Objectif métier** : produire des hypothèses de mortalité propres au portefeuille pour le
  pilotage d'un régime de retraite complémentaire en points fonctionnant par répartition
  (horizon de viabilité, dérive des réserves), conformément à l'exigence Best Estimate de
  Solvabilité 2. Les données du régime étant trop peu profondes pour une table endogène,
  on ajuste une table de référence « de place ».
- **Périmètre** : population d'un régime de retraite obligatoire de non-salariés — actifs
  cotisants (observés 2007–2011) et allocataires : retraités directs et réversataires
  (observés 2003–2012). Population des « radiés » exclue (non observable). Deux tables
  produites : une masculine, une féminine. Plage d'âges d'ajustement : **40–85 ans** ;
  table finale étendue à 30–130 ans × 2007–2060 (étendue de la table de référence).

### Pipeline global (ordre d'exécution)

```
A. Préparation des données (§4, étapes 1–3)
B. Taux bruts : expositions, décès, estimateur actuariel/Hoem (étape 4)
C. Lissage Whittaker-Henderson 1D + backtesting 2012  [diagnostic / choix de la référence] (étapes 5–6)
D. Positionnement sur la table de référence : SMR | Logit | Dérive (étapes 7–9)
E. Fermeture de table (calendaire puis en âge, Denuit-Goderniaux) (étape 10)
F. Tests de validation et choix de méthode (étape 11)
G. Indicateurs de longévité et dérive (étape 12)
H. Suivi dynamique annuel de l'ajustement (étape 13)
I. Erreur d'estimation par Monte-Carlo (étape 14)
```

Le mémoire conclut au choix de la méthode **Dérive** (meilleur ajustement au passé),
la méthode Logit étant préférée « théoriquement » (meilleure extrapolation de tendance),
et la méthode SMR classée dernière. L'implémentation doit fournir les trois.

---

## 2. Données d'entrée

### 2.1 Données individuelles (avant agrégation)

Un enregistrement par individu et par année d'observation (fichiers annuels).

**Population « actifs cotisants »** — 1 fichier/an, années 2007–2011 :

| Variable | Format | Contraintes |
|---|---|---|
| `id` | string (identifiant crypté) | unique par fichier après dédoublonnage |
| `date_deces` | date ou null | dans l'année d'observation si renseignée |
| `annee_observation` | int | ∈ [2007 ; 2011] |
| `date_naissance` | date | âge ∈ [15 ; 70] ans sinon anomalie |
| `sexe` | int ∈ {1, 2} (1=H, 2=F) | si manquant → imputer 1 (population majoritairement masculine) |
| `date_installation` | date | peut précéder l'affiliation |
| `categorie` | code (chef) | — |
| `statut` | code (cotisant) | — |
| `departement` | code | non utilisé par le modèle |
| `metier` | code | non utilisé par le modèle |
| `assiette_brute` | float (€) | non utilisé par le modèle de mortalité |

**Population « allocataires »** (retraités directs + réversataires) — 2×1 fichier/an,
années 2003–2012 :

| Variable | Format | Contraintes |
|---|---|---|
| `id` | string | dédoublonner ; une seule observation pour les droits mixtes |
| `date_deces` | date ou null | — |
| `annee_observation` | int | ∈ [2003 ; 2012] |
| `date_naissance` | date | âge ∈ [50 ; 110] ans sinon anomalie |
| `sexe` | int ∈ {1, 2} | idem |
| `departement` | code | non utilisé |
| `date_entree_jouissance` | date (DATE_EJ) | — |
| `nb_points` | float | non renseigné en 2003 ; non utilisé par le modèle de mortalité |
| `categorie` | code ∈ {CE, CJT, AF, VF} | — |
| `statut` | code ∈ {DP, DR} | — |
| `motif_sortie` | code ∈ {décès, néant} | — |

### 2.2 Données agrégées (entrées effectives du cœur de calcul)

Toutes indexées par sexe g ∈ {M, F}, âge entier x, année calendaire entière t.

| Nom | Format | Dimensions | Unité | Contraintes |
|---|---|---|---|---|
| `L[g][x,t]` | matrice | âges × années d'observation | effectif (têtes) au 01/01/t | ≥ 0, entier |
| `D[g][x,t]` | matrice | idem | nombre de décès dans l'année t à l'âge x | ≥ 0, entier, D ≤ L |
| `E[g][x,t]` (ou `ER`, `exp`) | matrice | idem | exposition au risque (personnes-années) | > 0 là où définie |
| `n[g][x,t]` | matrice | idem | effectif d'âge x présent au début de l'année t | ≥ 0 |
| `c[g][x,t]` | matrice | idem | censures (sorties en cours d'année hors décès) | ≥ 0 ; peut être indisponible |
| `tr[g][x,t]` | matrice | idem | troncatures (entrées en cours d'année) | ≥ 0 ; peut être indisponible |

### 2.3 Table de référence externe

| Nom | Format | Dimensions | Unité | Contraintes |
|---|---|---|---|---|
| `q_ref[g][x,t]` | matrice | âges [30 ; 130] × années [2007 ; 2060] | probabilité annuelle de décès | ∈ ]0 ; 1], q_ref[130,t] = 1 |

Référence retenue par le mémoire : tables prospectives par sexe **« IA 2013 »** de
l'Institut des Actuaires (tables « de place », non publiques). Alternatives testées :
INSEE 2007-2060 (« INSEE 2060 lissée », mêmes étendues), TGH05/TGF05. Le choix de la
référence est un paramètre du modèle (voir §3) : la table qui minimise les indicateurs de
proximité avec la loi lissée du portefeuille est retenue.

---

## 3. Paramètres et hypothèses

| # | Nom | Rôle | Calibration décrite dans le mémoire | Contraintes / plage |
|---|---|---|---|---|
| P1 | `z` | Ordre des différences du critère de régularité Whittaker-Henderson | Choisi par essais ; le mémoire retient z = 1 | entier ≥ 1 |
| P2 | `h` | Poids fidélité/régularité de Whittaker-Henderson | Recherche pas à pas (dichotomie manuelle) : plus petit h tel que le test du χ² (voir étape 5) accepte H₀ « courbe lissée ≡ loi brute » ; le mémoire retient h = 6 pour z = 1 | h > 0 |
| P3 | `age_max_chi2` | Âge maximal de sommation du χ² de validation du lissage | Fixé à 85 ans (faible effectif au-delà, cf. analyse de variance) | — |
| P4 | `x_range_fit` | Plage d'âges du positionnement | [40 ; 85] : effectifs cohérents, ≈ 90 % de l'exposition ; formellement x* = [max(min(x∣L≠0), min(x_ref)) ; min(max(x∣L≠0), max(x_ref))] restreinte aux effectifs robustes | — |
| P5 | `t_range_fit` | Années d'observation du positionnement | [2007 ; 2011] (intersection données/référence ; les années 2003-2006 des allocataires servent uniquement à la validation) | — |
| P6 | `SMR` (méthode 1) | Coefficient multiplicatif unique | Estimateur du max. de vraisemblance sous modèle de Poisson : formule à l'étape 7 | > 0 ; ≈ 1 attendu |
| P7 | `alpha`, `beta` (méthode 2) | Pente et ordonnée de la relation entre logits | Moindres carrés (pondération par l'exposition annoncée) sur les logits, formules à l'étape 8 | alpha proche de 1 attendu |
| P8 | `p` (méthode 3) | Degré du polynôme local (Loess) | Minimisation de l'AIC = Σ Déviance + 2·ν ; le mémoire retient p = 2 (H et F) | entier ∈ {0,1,2,3} |
| P9 | `lambda` (méthode 3) | Taille de la fenêtre Loess (nb d'observations) ; demi-fenêtre h_loess = (λ−1)/2 | Minimisation de l'AIC conjointe avec p ; le mémoire retient λ = 33 (H), λ = 29 (F) | entier impair ≥ p+2 |
| P10 | `W(·)` (méthode 3) | Noyau de pondération Loess | Fonction d'Epanechnikov (choix repris de Planchet & Tomas) | — |
| P11 | `x_close` | Âge de début de fermeture de table | 85 ans : maximise le R² de la régression de fermeture, et âge au-delà duquel les résidus divergent | — |
| P12 | `x_max` | Âge limite de fin de vie | Hypothèse : 130 ans, q_{130}(t) = 1 ∀t | — |
| P13 | `seuil_test` | Niveau des tests statistiques | Quantiles à 99,5 % pour χ² / vraisemblance ; 1,96 (95 %) pour signes, runs et IC | — |
| P14 | `K_sim_taux` | Nb de simulations Monte-Carlo pour l'erreur des taux bruts | Fixé à 1 000 | ≥ 1000 |
| P15 | `K_sim_param` | Nb de simulations pour l'erreur des paramètres (Logit) | Fixé à 10 000 | ≥ 10000 |
| P16 | `alpha_conf` | Seuil des intervalles/bandes de confiance | 5 % (confiance 95 %) | — |
| P17 | `seuil_smr_suivi` (α %) | Seuil de déclenchement du repositionnement dans le suivi dynamique | Non calibré dans le mémoire — au choix du gestionnaire | — |

**Hypothèses structurantes** :

- H1 — Forces de mortalité **constantes par morceaux** sur chaque carré [x, x+1[ × [t, t+1[ :
  `φ_{x+γ}(t+θ) = φ_x(t)` pour 0 ≤ γ < 1, 0 ≤ θ < 1, x et t entiers. D'où les conversions :

  ```
  q_x(t) = 1 − exp(−φ_x(t))        φ_x(t) = −ln(1 − q_x(t))
  ```

- H2 — Décès ~ Poisson : `D_{x,t} ~ Poisson(E_{x,t} · φ_x(t))` (individus indépendants,
  approximation binomiale → Poisson).
- H3 — Pour l'estimateur actuariel : censures et troncatures exposées au risque une
  demi-année ; décès en fin d'année.
- H4 — Étude en temps discret : âges et années entiers.

---

## 4. Formules et logique de calcul

Sauf mention contraire, tout est fait **séparément par sexe**. Notations : x = âge,
t = année calendaire, `q_x(t)` probabilité de décès annuelle, `φ_x(t)` force de mortalité,
chapeau ^ = quantité estimée/ajustée, exposant `ref` = table de référence.

---

### Étape 1 — Nettoyage et retraitements des données individuelles

Entrées : fichiers individuels (§2.1). Sorties : base individuelle propre.

1. Concaténer les fichiers annuels par population ; fusionner retraités directs et
   réversataires (1 observation par individu à droits mixtes).
2. Supprimer les doublons exacts (lignes identiques sur un même fichier).
3. `sexe` hors {1,2} ou manquant → 1.
4. Ages aberrants : signaler si âge ∉ [15;70] (actifs) ou ∉ [50;110] (allocataires).
5. Incohérences inter-annuelles : changement de date de naissance ou de sexe entre deux
   fichiers → retenir le sexe masculin (surexposition) ; reconstituer la date de naissance
   via les informations de troncature/censure.
6. Vérifier la cohérence des transitions d'état (pas de retour actif après retraite ou
   décès).

Cas particuliers : aucun individu supprimé pour anomalie d'âge (taux < 0,001 %) — on
corrige, on ne filtre pas.

---

### Étape 2 — Agrégation en comptages par (sexe, âge, année)

Entrées : base individuelle. Sorties : `n[x,t]`, `D[x,t]`, `c[x,t]`, `tr[x,t]`, `L[x,t]`.

- Âge x = âge atteint au 01/01/t (âge à la date de l'exercice).
- `n_x^t` = effectif d'âge x présent au début de l'année t ;
  `d_x^t` = décès d'âge x au cours de t ; `c_x^t` = censures ; `tr_x^t` = troncatures.
- Relation de chaînage (contrôle de cohérence) :

  ```
  n_x^{t} = n_x^{t-1} − d_x^{t-1} − c_x^{t-1} + tr_x^{t-1}
  ```

- Concaténer les deux populations (actifs + allocataires) avant le calcul des taux : la
  surface d'exposition finale couvre tous les âges.

---

### Étape 3 — Exposition au risque

Entrées : comptages de l'étape 2. Sortie : `E[x,t]` (= `exp_x^t`).

**Estimateur actuariel** (retenu — censures/troncatures non identifiables exhaustivement) :

```
exp_x^t = (n_x^t + n_x^{t+1} + d_x^t) / 2
        = n_x^t + (tr_x^t − c_x^t) / 2
```

(Les deux écritures sont équivalentes via la relation de chaînage.)

Variante de référence (si les dates individuelles complètes sont disponibles) — Kaplan-Meier :

```
Ŝ_KM(t) = Π_{j=1}^{n} (L_j − D_j)/L_j = Π_j (1 − q̂_j)
```

avec L_j individus à risque à l'instant T_j, D_j décès dans [T_j ; T_{j+1}[. Le mémoire
présente KM mais **ne l'utilise pas** ; l'implémentation cible est l'estimateur actuariel.

Alternative individuelle exacte (utilisée pour la définition formelle, §4.1 du mémoire) :
pour chacun des L_{x,t} individus i, (δ_i, τ_i) avec δ_i ∈ {0,1} indicateur de décès et
τ_i durée d'observation dans l'année :

```
Σ_i τ_i = E_{x,t}      Σ_i δ_i = D_{x,t}
```

---

### Étape 4 — Taux bruts de mortalité (estimateur de Hoem / actuariel)

Entrées : `D`, `E` (ou `n`, `d`). Sorties : `q_brut[x,t]`, `var_q[x,t]`.

```
q̂_{x,t} = D_{x,t} / E_{x,t}                      (Hoem = MV = méthode des moments)
```

Avec l'estimateur actuariel explicitement :

```
q̂_x^t = d_x^t / (n_x^t + n_x^{t+1} + d_x^t)/2
```

Variance (loi de Bernoulli) — sert à identifier les zones instables :

```
var(q̂_{x,t}) = q_{x,t} · (1 − q_{x,t}) / L_{x,t}
```

Cas particuliers :
- E_{x,t} = 0 → taux non défini (NaN), exclu des ajustements.
- Zones instables identifiées dans le mémoire : âges [50 ; 56] et [92 ; 100] ;
  fluctuations d'échantillonnage fortes dès 85 ans → justifie P4 et P11.
- Borner q̂ à 1 si D > E (théoriquement impossible, robustesse numérique).

---

### Étape 5 — Lissage Whittaker-Henderson 1D (diagnostic, choix de la référence)

Entrées : `q_brut[x,t]` par année, expositions. Sorties : `q_lisse_WH[x,t]` (une loi
lissée par année d'exercice 2003…2011, âges ~16 à 104).

Critère à minimiser sur le vecteur q^lissé (par année t fixée) :

```
M = F + h·S
F = Σ_{i=age_min}^{age_max} w_i · (q̂_i − q_i^lissé)²          (fidélité)
w_i = E_i / Σ_j E_j                                            (poids = part d'exposition)
S = Σ_{i=age_min}^{age_max − z} (Δ^z q_i^lissé)²                (régularité)
```

avec Δ¹q_i = q_{i+1} − q_i et Δ^z = différence avant itérée z fois. Le mémoire retient
z = 1, donc S = Σ (q_{i+1}^lissé − q_i^lissé)².

Résolution : minimisation quadratique standard — en notant W = diag(w_i) et K_z la matrice
des différences d'ordre z, la solution fermée est :

```
q^lissé = (W + h·K_zᵀK_z)⁻¹ · W · q̂
```

(Le mémoire ne donne pas la forme matricielle mais elle est l'implémentation canonique.)

**Choix de h** : essais successifs en resserrant l'intervalle entre un h « trop lissé » et
un h « pas assez » ; on retient le premier h validant le test du χ² (H₀ : la courbe lissée
suit la même loi que les taux bruts), sommé jusqu'à 85 ans :

```
X²_empirique = Σ_{x=age_min}^{85} (l_x·q_x − l_x·q̂_x)² / (l_x·q̂_x)
```

où l_x·q_x = décès observés et l_x·q̂_x = décès prédits par la courbe lissée.
Valeurs retenues dans le mémoire : z = 1, h = 6.

---

### Étape 6 — Backtesting (validation rétroactive) et table du moment TG 03-12

Entrées : lois lissées 2003–2011, données 2012. Sorties : loi agrégée validée, choix de la
table de référence.

1. Agréger les 9 lois lissées 2003–2011 par moyenne pondérée par l'exposition :

   ```
   q̄_x = Σ_t E_{x,t}·q_x^lissé(t) / Σ_t E_{x,t}
   ```

2. Appliquer q̄ aux expositions 2012 → décès théoriques ; test du χ² au seuil 99,5 % contre
   les décès réels 2012.
3. Si rejet (cas du mémoire) : appliquer un **coefficient de dérive (drift)** sur la loi de
   sorte que le test soit satisfait → loi « TG 03-12 ». *(Formule du drift non explicitée —
   voir §6, Z5.)*
4. Comparer la loi TG 03-12 (et les lissages) aux tables candidates (TGH05, INSEE 2007-2060,
   IA 2013) converties en tables du moment, graphiquement et par indicateurs de proximité →
   sélectionner la table de référence `q_ref` (IA 2013 dans le mémoire).

Cette étape est un diagnostic : la table finale est produite par les étapes 7–10.

---

### Étape 7 — Méthode 1 : SMR (Standardized Mortality Ratio)

Entrées : `D`, `L` (ou `E`) sur x* = [40;85], t* = [2007;2011] ; `q_ref`.
Sorties : `SMR` (scalaire par sexe), `q_hat_SMR[x,t]` sur [30;130]×[2007;2060].

```
SMR = Σ_{(x*,t*)} D_{x*,t*}  /  Σ_{(x*,t*)} ( −L_{x*,t*} · ln(1 − q^ref_{x*}(t*)) )
```

(dénominateur = décès attendus sous la référence = Σ E·φ^ref, avec exposition approchée
par l'effectif L et φ^ref = −ln(1−q^ref)).

Table construite :

```
q̂_x(t) = SMR × q^ref_x(t)        pour x ∈ [30;130], t ∈ [2007;2060]
```

Justification : sous D ~ Poisson(E·Q·φ^ref), le MV de Q est le SMR.
Interprétation : SMR > 1 → sur-mortalité du portefeuille vs référence ; < 1 → sous-mortalité.

Variance et IC (Byar, cf. Breslow-Day / Bouyer), D = décès observés, E = décès attendus :

```
var(SMR) ≈ SMR / E

IC(1−α) :
 borne inf = (D/E)·(1 − 1/(9D) − u_{1−α/2}/(3·√D))³
 borne sup = ((D+1)/E)·(1 − 1/(9(D+1)) + u_{1−α/2}/(3·√(D+1)))³
```

*(Le mémoire imprime un signe « − » devant u dans la borne sup ; la forme standard de Byar
a un « + » — voir §6, Z8.)*

Cas particuliers : plafonner q̂ à 1 (si SMR > 1 et q_ref proche de 1) ; fermeture de table
requise au-delà de 85 ans (étape 10).

Dépendances : étapes 2–4 (D, L), table de référence.

---

### Étape 8 — Méthode 2 : Logit (modèle relationnel de Brass, 2 paramètres)

Entrées : `q_brut[x,t]` sur x* = [40;85], t* = [2007;2011] ; `L[x,t]` ; `q_ref`.
Sorties : `alpha`, `beta` (scalaires par sexe), `q_hat_logit[x,t]` sur [30;130]×[2007;2060].

Modèle linéaire sur les logits, lg(p) = ln(p/(1−p)) :

```
lg(q_{x*,t*}) = α · lg(q^ref_{x*,t*}) + β + ε_{x*,t*}
```

α capte l'écart proportionnel uniforme sur tous les âges ; β module l'écart de tendance.

Critère d'estimation annoncé (moindres carrés pondérés par l'exposition, sur les taux) :

```
Σ | L_{x,t} · (q_x(t) − q̂_x(t)) |  →  min
```

Formules explicites données par le mémoire (forme MCO classique pente/ordonnée) :

```
α̂ = cov(y, ŷ)/var(y)  écrit comme :

α̂ = [ (1/n)·Σ_{t=2007}^{2011} Σ_{x=40}^{85} L_{x,t}·( q_{x,t}·q̂_{x,t} − mean(q·q̂) ) ]
     / [ (1/n)·Σ q_{x,t}² − mean(q̂)² ]

β̂ = ȳ − α̂·x̄        où  x̄ = (1/n)·Σ x_i
```

*(Ces expressions telles qu'imprimées sont incohérentes — pondération, variables q vs
logits — voir §6, Z2. Implémentation recommandée : MCO pondérés par L_{x,t} de
y = lg(q_brut) sur z = lg(q_ref) : α̂ = cov_w(z,y)/var_w(z), β̂ = ȳ_w − α̂·z̄_w.)*

Reconstruction de la table (formule du mémoire, p.52) :

```
q̂_x(t) = exp(α̂ + β̂·lg(q^ref_x(t))) / (1 + exp(α̂ + β̂·lg(q^ref_x(t))))
```

*(⚠ rôles α/β inversés par rapport au modèle de régression — voir §6, Z1. Forme cohérente
avec la régression : q̂ = expit(α̂·lg(q^ref) + β̂).)*

Propriété (Jensen, logit concave sur ]0;½[) : E[logit q̂] ≤ logit q ⇒ le modèle
sous-estime q quand q < ½ et le surestime au-delà.

Choix formel de la plage d'âges :

```
x* = [ max(min{x : L_{x,t}≠0}, min(x_ref)) ; min(max{x : L_{x,t}≠0}, max(x_ref)) ]
```

Dépendances : étapes 2–4, table de référence. Fermeture requise (étape 10).

---

### Étape 9 — Méthode 3 : Dérive (lissage Loess local + dérives de la référence)

Entrées : `D[x]`, `E[x]` agrégés sur la période d'observation (table du moment) ; `q_ref`.
Sorties : `q_hat_derive[x,t]` sur [30 ou 40 ; 130] × [2007 ; 2060].

#### 9a. Agrégation en table du moment

Agréger la surface (x,t) sur t ∈ [2007;2011] : D_x = Σ_t D_{x,t}, E_x = Σ_t E_{x,t}.

#### 9b. Modèle probabiliste

Vraisemblance individuelle exp(−τ_i·φ_x)·(φ_x)^{δ_i} ⇒ vraisemblance totale :

```
L(φ_x) = exp(−E_x·φ_x)·(φ_x)^{D_x}
l(φ_x) = −E_x·φ_x + D_x·ln(φ_x)
l'(φ_x) = 0  ⇔  φ̂_x = D_x / E_x       (taux central de mortalité)
```

équivalente à celle du modèle de Poisson : `D_x ~ Poisson(E_x · exp(ϑ(x)))` où
ϑ(x) = ln(φ_x) est une fonction lisse inconnue ⇒ cadre GLM Poisson / vraisemblance locale.

#### 9c. Lissage par vraisemblance locale (Loess, Cleveland & Devlin)

Autour de chaque point x_i, approximation polynomiale de degré p (Taylor) :

```
ϑ(x_j) ≈ ϑ(x_i) + ϑ'(x_i)(x_j−x_i) + … + ϑ^{(p)}(x_i)/p!·(x_j−x_i)^p ≡ xᵀβ
x = (1, x_j−x_i, …, (x_j−x_i)^p)ᵀ ,  β = (β_0,…,β_p)ᵀ ,  β_v = ϑ^{(v)}(x_i)/v!
```

Poids de fenêtre (noyau d'Epanechnikov W, demi-fenêtre h = (λ−1)/2) :

```
w_j = W(|x_j − x_i|/h)   si |x_j − x_i|/h ≤ 1,   0 sinon
W(u) = ¾·(1 − u²)        (Epanechnikov)
```

Log-vraisemblance locale à maximiser en β pour chaque x_i :

```
L(β | λ, x_i) = Σ_{j=1}^{n} l(y_j, x_jᵀβ) · w_j
```

où l(y_j, ·) est la log-vraisemblance Poisson du point j : l = −E_j·e^{x_jᵀβ} + D_j·x_jᵀβ.
Estimateur : ϑ̂(x_i) = β̂_0 ⇒ φ̂_x = exp(β̂_0), puis q̂_x = 1 − exp(−φ̂_x).

#### 9d. Sélection de (p, λ) par AIC

```
AIC = Σ Déviance + 2·ν
```

où ν = degrés de liberté effectifs du lissage (trace de l'opérateur ; le plus haut degré
du polynôme dans le texte du mémoire — voir §6, Z6) et Déviance = déviance Poisson
(formule à l'étape 11). Grille sur p ∈ {0..3} × λ ; retenir le couple au premier
minimum/plateau de l'AIC après la forte descente. Mémoire : p = 2, λ = 33 (H) / 29 (F).

#### 9e. Projection par les dérives de la référence

La table du moment lissée (année de base t₀ = 2007) est projetée en appliquant les dérives
des **forces de mortalité de la référence** :

```
ratio_ref_x(t) = φ^ref_x(t+1) / φ^ref_x(t)

φ̂_x(t+1) = φ̂_x(t) · ratio_ref_x(t)          (t = 2007, …, 2059)
q̂_x(t+1) = 1 − exp(−φ̂_x(t+1))
```

*(La formule d'application itérative n'est pas écrite dans le mémoire, qui dit seulement
« nous appliquons les dérives calculées sur la table de référence φ_x(t+1)/φ_x(t) » —
interprétation à valider, §6, Z7.)*

Dépendances : étapes 2–4, table de référence. Fermeture requise (étape 10).

---

### Étape 10 — Fermeture de table (Denuit & Goderniaux)

Entrées : `q_hat[x,t]` d'une méthode (valide sur x ≤ 85, t ∈ [2007;2060]).
Sorties : table complète q̂ sur [x_min ; 130] × [2007 ; 2060].

#### 10a. Fermeture « années calendaires » (méthode Dérive uniquement)

Les taux au-delà de la dernière année d'observation (2012–2060) sont obtenus en reproduisant
la même estimation (application continue des dérives de la référence jusqu'à 2060, cf. 9e).
Pour SMR et Logit, la projection calendaire est automatique (q_ref couvre 2007–2060).

#### 10b. Fermeture « âge » (log-quadratique contrainte)

Modèle, ajusté séparément **pour chaque année calendaire t** (t = 2007,…,2060) par MCO :

```
ln q_x(t) = a_t + b_t·x + c_t·x² + ε_x(t),    ε_x(t) i.i.d. N(0, σ²)
```

Deux contraintes de fermeture :

```
q_130(t) = 1        ∀t          (âge limite de vie x_max = 130)
∂q_x(t)/∂x |_{x=130} = 0  ∀t     (tangente horizontale / inflexion en x_max)
```

Ces contraintes ⇒ x_max est racine double du polynôme ⇒ relation :

```
a_t + b_t·x + c_t·x² = c_t·(130 − x)²
```

Les c_t sont estimés par MCO sur les séries {q̂_x(t), x = x_t*, x_t*+1, …} de l'année t
(x_t* = premier âge de la zone de fermeture). Formule finale appliquée au-delà de 85 ans :

```
ln(q̂_x) = ln(q̂_85) · ( (x_max − x)/(x_max − 85) )²      pour x ∈ ]85 ; 130]
```

Contrôles : continuité au point de jonction x = 85 (pas de cassure), monotonie croissante
en âge, q̂_130 = 1.

Alternative documentée (annexe du mémoire, non retenue) — Coale-Kisker sur les taux
instantanés :

```
μ_{x,t} = μ_{x−1,t} · exp(k_80 + s·(x − 80))     pour x ∈ [80 ; 109]
k_80 = ln(μ_80/μ_65)/15
s = −[ ln(μ_79/μ_110) + 31·k_80 ] / 465
contraintes : μ_110 = 1 (hommes), 0,8 (femmes)
```

Dépendances : étapes 7, 8 ou 9.

---

### Étape 11 — Tests de validation et sélection de la méthode

Entrées : pour chaque méthode m ∈ {SMR, Logit, Dérive} : `q_hat_m[x,t]`, données observées
D, L, E sur x ∈ [40;85], t ∈ [2007;2011]. Sorties : tableau de tests, méthode retenue.

Notation : φ̂_x(t) = −ln(1−q̂_x(t)) ; décès prédits D̂_{x,t} = E_{x,t}·φ̂_x(t) (ou L·q̂).

**11a. Résidus** (par x,t) :

```
réponse   : r_{x,t} = q_x(t) − q̂_x(t)
Pearson   : r_{x,t} = (D_{x,t} − L_{x,t}·q̂_x(t)) / sqrt( var[L_{x,t}·q̂_x(t)] )
déviance  : r_{x,t} = signe(D_{x,t} − L_{x,t}·q̂_x(t)) · sqrt( Déviance_{x,t} )
```

Comptage des résidus standardisés |r| > 2 et |r| > 3 (méthode préférée = la moins nombreuse).

**11b. Test du rapport de vraisemblance** : distance de χ² entre décès observés et prédits,
comparée au quantile 99,5 % de la loi χ² (H₀ : le modèle décrit la mortalité observée).

**11c. Test du SMR global** (H₀ : SMR = 1), D = Σ décès observés, E = Σ décès prédits :

```
SMR = Σ_{(x,t)} D_{x,t} / Σ_{(x,t)} E_{x,t}·φ̂_x(t)

ξ^SMR = 9 · ( 1 − 1/9 − (D/E)^{1/3} )²        (statistique imprimée dans le mémoire)
ξ^SMR ~ N(0,1) sous H₀ ; rejet si |ξ| > quantile
```

*(Forme vraisemblablement tronquée d'une statistique de Byar — voir §6, Z9.)*

**11d. Quantités globales d'ajustement** :

```
χ² = Σ_{x,t} (D_{x,t} − E_{x,t}·φ̂_x(t))² / ( E_{x,t}·φ̂_x(t)·(1 − φ̂_x(t)) )       → min

R² = 1 − Σ_{x,t}( D_{x,t}/E_{x,t} − φ̂_x(t) )² / Σ_{x,t}( D_{x,t}/E_{x,t} − mean(D/E) )²   → max
     (formule du mémoire imprimée avec typos ; forme standard ci-dessus, cf. §6, Z10)

MAPE = 100 · Σ_{x,t} | (D_{x,t}/E_{x,t} − φ̂_x(t)) / (D_{x,t}/E_{x,t}) | / Σ_{x,t} D_{x,t}   → min

Déviance_{x,t} = 2·( D_{x,t}·ln(D_{x,t}/(E_{x,t}·φ̂_x(t))) − (D_{x,t} − E_{x,t}·φ̂_x(t)) )
Déviance totale = Σ_{x,t} Déviance_{x,t}                                            → min
(convention : terme nul si D_{x,t} = 0)
```

**11e. Test des signes** (Forfar et al.) — équilibre sur/sous-lissage.
sign_{x,t} = signe(q̂_{x,t} − q_{x,t}) ; n₊, n₋ = nb de signes positifs/négatifs ;
H₀ : médiane(sign) = 0 (autant de + que de −) :

```
ξ^SIG = ( |n₊ − n₋| − 1 ) / sqrt(n)        n = n₊ + n₋
ξ^SIG ~ N(0,1) sous H₀ ; p-valeur = 2·(1 − Φ(|ξ^SIG|)) ; rejet si |ξ| > 1,96
```

**11f. Test des runs** (Debón et al.) — alternance des signes. Nombre de runs = nombre de
séquences maximales de signes consécutifs identiques :

```
μ = 2·n₊·n₋/(n₊+n₋) + 1            ← moyenne théorique
σ² = 2·n₊·n₋·(2·n₊·n₋ − n₊ − n₋) / ( (n₊+n₋)²·(n₊+n₋−1) )
ξ^RUN = (nb_runs − μ)/σ  ~ N(0,1) sous H₀ ; rejet si |ξ^RUN| > 1,96
```

*(Le mémoire écrit μ = 2n₊n₋/(n₊+n₋) − 1 ; la formule standard de Wald-Wolfowitz est
+1 — voir §6, Z11.)*

**11g. Cohérence des tendances** (à partir des tables fermées) — indicateurs
générationnels calculés sur les diagonales (t+k, x+k), avec l_{x,t} nombre de survivants :

```
l_{x+1,t+1} = l_{x,t}·(1 − q̂_x(t))            (l_{x0,·} = 100 000)

Espérance de vie générationnelle : e_{x,t} = Σ_{k=1}^{∞} l_{x+k,t+k} / l_{x,t}

Âge médian au décès : Med[T_x] = âge m tel que l_{m,t+(m−x)} = l_{x,t}/2

Entropie : H_{x,t} = − Σ_{k≥1} l_{x+k,t+k}·ln(l_{x+k,t+k}) / Σ_{k≥1} l_{x+k,t+k}
           (le mémoire omet le ln — reconstitution, voir §6, Z12)

Espérance de vie générationnelle partielle sur n années :
EV_{x,t(x:x+n)} = Σ_{h=1}^{n} Π_{u=0}^{h−1} (1 − q_{x+u,t+u})
```

**Règle de sélection** : retenir la méthode acceptée par les tests (H₀) pour les deux
sexes et dominante sur les quantités 11d, sous réserve de tendances (11g) plausibles.
Résultat du mémoire : Dérive > Logit > SMR.

Dépendances : étapes 7–10.

---

### Étape 12 — Coefficients d'amélioration / dérive de longévité

Entrées : table finale q̂. Sortie : surface `improvement[x,t]`.

```
dérive_{x,t} = ( q_{x,t+1} − q_{x,t} ) / q_{x,t+1}
```

Attendu : valeurs négatives à tout âge (amélioration continue de la survie).
Restitution : gain d'espérance de vie en jours/an (≈ +44 j/an en 2015 → +31 j/an en 2060
pour les hommes dans le mémoire — ordre de grandeur de contrôle, pas une cible).

---

### Étape 13 — Suivi dynamique de l'ajustement (procédure de contrôle qualité annuelle)

Entrées : nouveaux comptages annuels D, E ; table ajustée en vigueur ; historique des SMR_t.
Sortie : décision {conserver | recalculer SMR global | repositionner}.

Chaque année t_new :

1. Calculer les taux bruts de l'année (étapes 2–4) **sans refaire d'ajustement**.
2. Calculer l'indice annuel :

   ```
   SMR_{t} = Σ_x D_{x,t} / Σ_x (−L_{x,t}·ln(1 − q^ref_x(t)))
   ```

3. **Test de Dixon** (test d'outlier) de SMR_{t_new} contre la distribution des n SMR_t des
   années précédentes (détecter une valeur non représentative parmi les extrêmes).
4. Décision :
   - Dixon non significatif → conserver l'ajustement jusqu'au test suivant.
   - Dixon significatif → recalculer le SMR **global** sur toute la période de données ;
     - si |ΔSMR global| > seuil α % (P17) → repositionnement complet (étapes 7–11) sur
       l'ensemble des données ;
     - sinon → conserver l'ajustement.

Complément de pilotage : calculer la sensibilité des provisions à ±1 % de SMR.

---

### Étape 14 — Erreur d'estimation (fluctuations d'échantillonnage, Monte-Carlo)

#### 14a. Risque sur les taux bruts (méthodes SMR et Dérive) — risque mutualisable

Entrées : q̂_{x,t}, expositions arrondies n_{x,t} ; K = K_sim_taux = 1000.
Sorties : IC ponctuels sur q, bandes de confiance sur les espérances de vie.

Modèle de simulation : D_{x,t} = Σ_{i=1}^{n_{x,t}} Y_i, Y_i ~ Bernoulli(q_{x,t}) i.i.d.
Pour chaque simulation k : q^k_{x,t} = (1/n_{x,t})·Σ Y_i. Approximation normale :

```
q̂_{x,t} ~ N( q_{x,t} ,  q_{x,t}·(1 − q_{x,t}) / n_{x,t} )
q̂_{x,t} = q_{x,t} + ε_{x,t},   ε ~ N(0, q(1−q)/n)
```

Coefficient de variation par (x,t) :

```
cv_{x,t} = sqrt( (1/(K−1))·Σ_k ( q^k_{x,t} − mean_k(q^k_{x,t}) )² ) / mean_k(q^k_{x,t})
```

IC ponctuel au niveau 1−α :

```
q_{x,t} ∈ q̂_{x,t} ± u_{α/2} · sqrt( q̂_{x,t}·(1 − q̂_{x,t}) / n_{x,t} )
```

Tables extrêmes : q̂ ± 1,96·σ_{x,t}, puis application de la méthode retenue (Dérive) à
chaque jeu simulé pour obtenir des tables complètes simulées.

Bandes de confiance via l'espérance de vie générationnelle partielle : pour chaque
simulation k, EV^k_{x,t(x:x+n)} = Σ_{h=1}^n Π_{u=0}^{h−1}(1 − q^k_{x+u,t+u}) ; les bornes
EV^i (quantile α/2 des K valeurs) et EV^s (quantile 1−α/2) définissent :

```
P( EV^i_{x,t} < EV^k_{x,t} < EV^s_{x,t} ) = 1 − α
```

puis on remonte aux q^k des simulations réalisant ces bornes pour encadrer la table.
Paramétrage mémoire : x₀ = 60, n = 35 (60→95), t ∈ [2007;2011], 1−α = 95 %.
Pour le SMR : même procédé, IC direct sur le SMR (Byar).

#### 14b. Risque sur les paramètres (méthode Logit) — risque systématique

Entrées : q̂ₓ, q_ref ; K = K_sim_param = 10 000.
Modèle : y_x = a·z_x + b + ε_x, avec y = ln(q̂/(1−q̂)), z = ln(q_ref/(1−q_ref)),
ε ~ N(0, σ_ε). θ = (a, b).

Pour chaque simulation k : simuler les taux bruts (cf. 14a), régresser les logits →
θ^k = (a^k, b^k), reconstruire :

```
ŷ^k_x = a^k·z_x + b^k          q_x(θ̂^k) = exp(a^k·z_x + b^k)/(1 + exp(a^k·z_x + b^k))
```

Coefficient de dispersion par âge :

```
ω_x = sqrt( E[ (q^k_x(θ̂^k) − q_x(θ̂))² ] )         c(ω_x) = ω_x / q_x(θ̂)
```

Bandes de confiance : EV générationnelle partielle à 40 ans sur 45 ans (couvre toute la
plage d'adéquation) ; quantiles 2,5 %/97,5 % des K simulations → couples de paramètres
θ^inf, θ^sup → bornes EV^i, EV^s.

---

### Étape 15 (hors cœur du modèle) — Impact portefeuille

Le mémoire injecte les tables produites dans l'outil de projection du régime (démographie,
cotisations/prestations, réserves, horizon de viabilité). Cet outil n'est **pas spécifié**
dans le mémoire (hypothèses propriétaires : évolution des effectifs −1,70 %/an → −0,21 %,
âges de départ par génération, participation de l'État…). Hors périmètre de
l'implémentation ; les sorties du modèle (tables q̂ par sexe) en sont l'interface.

---

## 5. Structure de sortie attendue

### Sorties principales

1. **Tables de mortalité prospectives finales** (une par sexe et par méthode) :
   - Format recommandé : DataFrame long → export Excel/CSV.
   - Colonnes : `sexe` ∈ {M,F}, `methode` ∈ {SMR, Logit, Derive}, `age` (int, 30–130),
     `annee` (int, 2007–2060), `qx` (float ]0;1]), et optionnellement `phi_x`, `lx`
     (racine 100 000).
   - Contraintes de validité : q_130 = 1 ; monotonie croissante en âge au-delà du point de
     jonction ; continuité en x = 85 ; dérives (étape 12) négatives.

2. **Paramètres estimés** (dict/JSON) : `SMR` (+ IC), `alpha`, `beta` (+ dispersion),
   `p`, `lambda`, `AIC`, `h`, `z`.

3. **Tableau de tests de validation** (DataFrame) : par sexe × méthode : χ², quantile,
   p-valeur, H acceptée pour {vraisemblance, SMR-test, signes, runs} ; comptes de résidus
   >2/>3 ; χ², R², MAPE, déviance ; âge médian, entropie, EV partielle par âge pivot.

4. **Sorties d'incertitude** : `cv[x,t]`, bornes q^i/q^s, tables EV (centrale, inf, sup)
   par année, amplitude Δ_sup/inf.

5. **Décision de suivi dynamique** : {SMR_t historisés, statistique de Dixon, décision}.

### Restitutions graphiques mentionnées dans le mémoire

- Surfaces 3D : expositions, décès, q bruts, tables ajustées complètes (âge × année).
- Courbes q̂ vs observations par année et par sexe ; taux bruts vs lissés avec bornes.
- Résidus (réponse, Pearson, déviance) par âge.
- AIC vs degrés de liberté (sélection Loess).
- log q_x avant/après fermeture (contrôle de jonction).
- Coefficients d'amélioration par âge et année.
- Espérance de vie à 55 ans par méthode vs observations ; EV partielles avec bornes.
- Coefficients de variation (surface âge × année) ; coefficients de dispersion par âge.

---

## 6. Zones d'ombre / hypothèses à valider

- **Z1 — Inversion α/β dans la reconstruction Logit** (p. 52) : la régression est définie
  comme lg(q) = α·lg(q_ref) + β, mais la formule de reconstruction imprime
  q̂ = expit(α̂ + β̂·logit q_ref). Interprétation retenue : q̂ = expit(α̂·lg(q_ref) + β̂)
  (cohérente avec le modèle de Brass et avec §8.2 du mémoire où y = a·z + b). À valider.
- **Z2 — Estimation des paramètres Logit** : le critère annoncé est
  Σ|L·(q − q̂)| → min (norme L1 pondérée par l'exposition, sur les taux), mais les
  formules explicites données sont des MCO (cov/var) écrites sur des quantités ambiguës
  (q·q̂ au lieu des logits, pondération L incohérente, n non défini). Implémentation
  recommandée : MCO pondérés par L des logits observés sur les logits de référence.
  L'écart entre ces variantes doit être testé.
- **Z3 — Traitement des cellules D = 0 ou E = 0** dans les logits (lg(0) = −∞), le χ² et
  la déviance : non traité dans le mémoire. Proposition : exclure les cellules sans
  exposition ; convention 0·ln(0) = 0 dans la déviance.
- **Z4 — Whittaker-Henderson** : le mémoire ne donne pas la forme matricielle de
  résolution ni les bornes d'âges exactes par année (le tableau montre 16→104) ; le choix
  de h est un processus manuel « pas à pas » non algorithmique. La statistique
  X²_empirique utilise l_x et q_x sans définir l_x (interprété : effectif/exposition à
  l'âge x). Le seuil du test (quantile, ddl) n'est pas précisé pour cette étape.
- **Z5 — Drift du backtesting 2012** : « nous procédons au calcul d'un drift, un
  coefficient de dérive sur la loi obtenue qui nous permet de satisfaire ce critère » —
  aucune formule. Interprétation possible : coefficient multiplicatif uniforme sur les q̄
  (ou sur les φ) calé pour ramener le χ² sous le quantile 99,5 %. À valider.
- **Z6 — AIC Loess** : « ν est le plus haut degré du polynôme » selon le texte, mais le
  tableau des résultats donne des « degrés de liberté » non entiers (9,39 ; 4,32),
  cohérents avec des ddl effectifs (trace de la hat-matrix). Implémentation recommandée :
  AIC = Déviance totale + 2·tr(H). À valider.
- **Z7 — Application des dérives (méthode Dérive)** : la formule d'itération
  φ̂_x(t+1) = φ̂_x(t)·φ^ref_x(t+1)/φ^ref_x(t) est une interprétation ; le mémoire dit
  seulement « appliquer les dérives calculées sur la table de référence ». De même la
  « fermeture calendaire » (reproduction de l'estimation sur 2012–2060) n'est pas
  formalisée.
- **Z8 — IC de Byar du SMR** : la borne supérieure imprimée porte un signe « − » devant
  u_{1−α/2} ; la formule standard de Byar a un « + ». Implémenter la forme standard.
- **Z9 — Statistique du test SMR** : ξ^SMR = 9·(1 − 1/9 − (D/E)^{1/3})² telle qu'imprimée
  n'est ni centrée ni de variance 1 (il manque vraisemblablement un facteur en D et une
  racine ; la forme de Byar usuelle est ξ = 3·√D·(1 − 1/(9D) − (D/E)^{1/3}), ~N(0,1)).
  Implémenter la forme de Byar référencée (Liddell 1960) et documenter l'écart.
- **Z10 — Formule du R²** : celle du mémoire comporte des sommations manquantes/typos au
  numérateur. Forme standard (1 − SSE/SST sur les taux centraux) retenue.
- **Z11 — Test des runs** : le mémoire écrit μ = 2n₊n₋/(n₊+n₋) − 1 et nomme la statistique
  ξ^SIG (collision avec le test des signes). Forme standard de Wald-Wolfowitz : μ = ... + 1.
  Implémenter la forme standard.
- **Z12 — Entropie** : la formule imprimée Σ l·(l)/Σ l omet visiblement un ln. Forme
  retenue : H = −Σ l·ln(l)/Σ l (à confirmer : certains auteurs normalisent différemment,
  p.ex. H de Keyfitz = −Σ l·ln(l)/Σ l en fonctions de survie normalisées).
- **Z13 — Exposition L vs E** : le mémoire utilise tantôt L_{x,t} (effectif au 01/01),
  tantôt E_{x,t} (exposition personnes-années) dans les formules (SMR : −L·ln(1−q_ref) ;
  χ² : E·φ). L'équivalence n'est exacte que si l'exposition ≈ effectif initial. Fixer une
  convention unique (E partout, calculée par l'estimateur actuariel) et documenter.
- **Z14 — Table de référence IA 2013** : propriétaire, non fournie. L'implémentation doit
  accepter toute table q_ref au format §2.3 (INSEE 2007-2060 utilisable pour les tests).
- **Z15 — Fermeture Denuit-Goderniaux** : le rôle exact des c_t estimés par MCO vs la
  formule finale fermée ln q̂_x = ln q̂_85·((130−x)/(130−85))² n'est pas totalement
  articulé (la formule fermée n'utilise en réalité que q̂_85 et x_max ; l'estimation des
  c_t est implicite). L'implémentation peut utiliser directement la formule fermée, ou
  la régression contrainte complète — comparer.
- **Z16 — Choix de l'âge x_t\*** (début de zone de fermeture par année) : noté mais jamais
  précisé ; on prend x* = 85 pour toutes les années (cohérent avec P11).
- **Z17 — MAPE** : le texte dit « les deux séries sont d'autant plus proches que sa valeur
  est proche de 1 », ce qui contredit la définition (un MAPE faible est meilleur ; valeurs
  du mémoire 11–28). Critère implémenté : MAPE → min.
- **Z18 — Test de Dixon** (suivi dynamique) : variante (Q de Dixon r10, r11…), seuil et
  taille d'échantillon non précisés. À paramétrer.
- **Z19 — Sous-mortalité 2009** : anomalie de données connue (baisse des décès en 2009),
  lissée de fait par l'agrégation 2007–2011. Aucun retraitement spécifique — ne pas en
  introduire.

---

## 7. Suggestions de tests unitaires (données synthétiques)

Tous les tests ci-dessous sont indépendants des données réelles du mémoire.

### T1 — Exposition actuarielle (étape 3)
- Input : n_x^t = 100, d_x^t = 10, c_x^t = 4, tr_x^t = 8.
- Alors n_x^{t+1} = 100 − 10 − 4 + 8 = 94 et
  exp = (100 + 94 + 10)/2 = **102** = n + (tr−c)/2 = 100 + 2. Vérifier l'égalité des deux
  écritures.

### T2 — Taux brut de Hoem (étape 4)
- Input : D = 5, E = 200 → q̂ = **0,025**. Variance avec L = 200 :
  0,025·0,975/200 = **1,21875e-4**.
- Cas limite : E = 0 → NaN (pas d'exception non gérée).

### T3 — Conversions q ↔ φ (hypothèse H1)
- q = 0,01 → φ = −ln(0,99) ≈ **0,0100503** ; aller-retour 1 − exp(−φ) = q à 1e-12 près.
- q = 1 → φ = +inf géré (fermeture : q_130 = 1).

### T4 — Whittaker-Henderson (étape 5)
- Propriété 1 (h → 0) : q^lissé → q̂ (fidélité pure). Tester ‖q^lissé − q̂‖∞ < 1e-8 avec
  h = 1e-10.
- Propriété 2 (h → ∞, z = 1) : q^lissé → constante = moyenne pondérée par w des q̂.
  Input : q̂ = [0,1 ; 0,2 ; 0,3], w = [0,5 ; 0,25 ; 0,25], h = 1e10 →
  toutes les valeurs ≈ 0,5·0,1+0,25·0,2+0,25·0,3 = **0,175**.
- Propriété 3 : si q̂ est déjà affine en x et z = 2, alors q^lissé = q̂ pour tout h
  (S = 0 exactement).

### T5 — SMR (étape 7)
- Input synthétique : 2 âges × 1 an, L = [1000, 1000], q_ref = [0,01 ; 0,02],
  D = [15, 30].
- Décès attendus = 1000·(−ln(0,99)) + 1000·(−ln(0,98)) ≈ 10,0503 + 20,2027 = 30,2530.
- SMR = 45 / 30,2530 ≈ **1,4875**. Table : q̂ = SMR·q_ref = [0,014875 ; 0,029750].
- Propriété : si D_x = −L·ln(1−q_ref_x) exactement ∀x, alors SMR = 1.

### T6 — Logit (étape 8)
- Construire q_ref sur x = 40..85 (p.ex. q_ref = expit(−9 + 0,08·x)) et poser
  q_obs = expit(a·logit(q_ref) + b) avec a = 0,95, b = 0,10, sans bruit, expositions
  constantes.
- La régression pondérée doit rendre α̂ = **0,95** et β̂ = **0,10** à 1e-10 près, et la
  reconstruction q̂ doit reproduire q_obs exactement (test aussi de Z1 : si l'implémentation
  inverse α/β, ce test échoue).
- Propriété de Jensen : avec bruit binomial simulé et q < 0,5, vérifier
  mean(logit(q̂_sim)) ≤ logit(q_vrai) (en espérance sur beaucoup de tirages).

### T7 — Loess / vraisemblance locale Poisson (étape 9)
- MV local sans lissage : un seul âge, D = 12, E = 400 → φ̂ = 12/400 = **0,03**
  (maximum de −E·φ + D·ln φ).
- Polynôme exact : si ln(D_x/E_x) est exactement quadratique en x et p = 2, le lissage
  restitue φ̂_x = D_x/E_x à la tolérance numérique près, quel que soit λ.
- Poids d'Epanechnikov : λ = 5 → h = 2 ; pour x_j − x_i = 0, 1, 2, 3 →
  w = ¾·[1, 0,75, 0, 0] (nullité hors fenêtre).

### T8 — Application des dérives (étape 9e)
- Input : φ̂_x(2007) = 0,02 ; référence avec φ^ref_x(t) = 0,03·0,98^{t−2007}.
- Alors φ̂_x(2010) = 0,02·0,98³ = **0,018824** et q̂ = 1 − exp(−0,018824).
- Propriété : si la table du moment coïncide avec la référence en 2007, la méthode Dérive
  reproduit exactement la référence sur toutes les années.

### T9 — Fermeture Denuit-Goderniaux (étape 10)
- Input : q̂_85 = 0,10, x_max = 130.
- q̂_130 = exp(ln(0,10)·((130−130)/45)²) = exp(0) = **1** ✔.
- q̂_85 (jonction) = exp(ln(0,10)·1) = **0,10** ✔ (continuité).
- q̂_{107,5} : ((130−107,5)/45)² = 0,25 → q̂ = 0,10^{0,25} ≈ **0,5623**.
- Propriété : x ↦ q̂_x strictement croissante sur ]85 ; 130] (car ln q̂_85 < 0 et le
  facteur quadratique décroît).

### T10 — Tests statistiques (étape 11)
- **Signes** : n₊ = 30, n₋ = 20 → ξ = (|30−20|−1)/√50 ≈ **1,2728** → H₀ non rejetée à
  95 % (|ξ| < 1,96) ; p-valeur = 2(1−Φ(1,2728)) ≈ 0,2031.
- **Runs** : séquence [+,+,−,−,+,−] → n₊ = 3, n₋ = 3, runs = 4 ;
  μ = 2·9/6 + 1 = 4, σ² = 2·3·3·(18−6)/(36·5) = 1,2 → ξ = (4−4)/√1,2 = **0** (lissage
  parfait au sens des runs).
- **Déviance Poisson** : D = 10, E·φ̂ = 10 → déviance = **0**. D = 12, E·φ̂ = 10 →
  2·(12·ln(1,2) − 2) ≈ **0,3754**.
- **χ² cellule** : D = 12, E·φ̂ = 10, φ̂ = 0,01 → (2)²/(10·0,99) ≈ **0,4040**.
- **R²** : si q̂ ≡ D/E exactement, R² = **1** et MAPE = **0**.

### T11 — Table de survie et indicateurs (étape 11g)
- Table jouet à 3 âges avec q constants q = 0,5, l_0 = 8 : l = [8,4,2,1,…] ;
  e_0 = (4+2+1+0,5+…)/8 = **1** (série géométrique : Σ_{k≥1} 0,5^k·8 / 8 = 1).
  Vérifie e_x = p/(1−p) pour q constant (ici p = 0,5 → e = 1).
- EV partielle : q_{x+u,t+u} = 0,5 ∀u, n = 2 → EV = 0,5 + 0,25 = **0,75**.
- Âge médian : q = 0,5 constant → Med[T_0] = **1** (l_1 = l_0/2).

### T12 — Coefficients d'amélioration (étape 12)
- q_{x,t} = 0,020, q_{x,t+1} = 0,019 → dérive = (0,019−0,020)/0,019 ≈ **−0,05263**
  (négatif = amélioration ✔).

### T13 — Monte-Carlo taux bruts (étape 14a)
- q = 0,3, n = 2 : les seules valeurs possibles de q̂ sont {0 ; 0,5 ; 1} avec
  probabilités {0,49 ; 0,42 ; 0,09} (exemple du mémoire à reproduire exactement en
  énumération exhaustive).
- Loi des grands nombres : q = 0,1, n = 10 000, K = 2 000 → mean_k(q̂^k) = 0,1 ± 3σ/√K et
  cv_{x,t} ≈ sqrt(0,1·0,9/10 000)/0,1 = **0,03** à 10 % près.
- IC : la couverture empirique de q̂ ± 1,96·√(q̂(1−q̂)/n) doit être ≈ 95 % sur les K
  simulations (npq suffisamment grand).

### T14 — EV générationnelle partielle et bornes (étape 14a/b)
- Avec K simulations d'une table constante q = 0,5 sans bruit, EV^i = EV^s = EV centrale
  (bandes dégénérées). Avec bruit, vérifier EV^i ≤ EV_centrale ≤ EV^s et monotonie de
  EV en q (q plus élevé ⇒ EV plus faible) : sur deux jeux q_A < q_B uniformément,
  EV(q_A) > EV(q_B).

### T15 — Pipeline d'intégration (bout en bout)
- Générer une population synthétique dont la mortalité vraie est exactement
  q_vrai = SMR₀·q_ref (SMR₀ = 0,9), expositions grandes (n = 10⁶ par âge).
- Attendus : SMR estimé ≈ 0,9 (±0,01) ; Logit : α̂ ≈ 1, expit(β̂ + logit q_ref) ≈ 0,9·q_ref
  sur la plage centrale ; méthode Dérive ≈ 0,9·q_ref en 2007 puis dérives de la référence ;
  les trois tables fermées satisfont q_130 = 1 et les tests de l'étape 11 acceptent H₀.
