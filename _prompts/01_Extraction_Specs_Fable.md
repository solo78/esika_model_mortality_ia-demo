
Tu vas analyser le mémoire actuariel PDF fourni en pièce jointe. Ton objectif
n'est PAS de résumer le mémoire, et n'est PAS de reproduire les résultats
numériques présentés dans le document. Ton seul objectif est de produire une
spécification technique structurée du MODÈLE lui-même (formules, logique de
calcul, structure des données), exploitable directement par un autre
développeur/modèle pour implémenter le modèle en code (Python), sans qu'il
ait besoin de relire le mémoire ni de disposer du dataset original.

Produis ta réponse en suivant EXACTEMENT la structure ci-dessous. Sois explicite
et exhaustif sur les formules — pas de prose ambiguë. Si une information est
manquante ou ambiguë dans le mémoire, indique-le clairement dans la section
"Zones d'ombre / hypothèses à valider" plutôt que de deviner silencieusement.

---

## 1. Contexte et objectif du modèle

- Type de modèle (ex: provisionnement IBNR, tarification, ALM, mortalité...)
- Objectif métier en 2-3 phrases
- Périmètre (branche, portefeuille, population concernée)

## 2. Données d'entrée

Pour chaque donnée d'entrée nécessaire :

- Nom de la variable
- Format attendu (scalaire, vecteur, matrice/triangle, série temporelle)
- Dimensions (ex: triangle 10 années d'origine x 10 périodes de développement)
- Unité (montants en K€, taux en %, etc.)
- Contraintes/validité (ex: valeurs positives, plage de taux plausible)

Ne cherche pas à extraire les valeurs réelles du mémoire ici — uniquement la
structure et la nature de chaque donnée d'entrée.

## 3. Paramètres et hypothèses

Pour chaque paramètre :

- Nom
- Rôle dans le modèle
- Méthode de calibration/estimation décrite dans le mémoire (la formule ou
  méthode, pas la valeur numérique elle-même)
- Contraintes ou plage de valeurs plausibles si mentionnées

## 4. Formules et logique de calcul

Pour CHAQUE étape de calcul, dans l'ordre d'exécution :

- Numéro d'étape et nom
- Formule mathématique explicite (notation LaTeX ou pseudo-code, pas de texte
  libre du type "on applique ensuite la méthode classique")
- Variables d'entrée de cette étape (référencer les noms de la section 2/3)
- Variable(s) de sortie produite(s)
- Dépendances (quelles étapes précédentes sont nécessaires)
- Cas particuliers / traitements d'exception mentionnés (ex: valeurs
  négatives, développement au-delà de la dernière période connue, etc.)

## 5. Structure de sortie attendue

- Format de sortie du modèle (DataFrame, dict, fichier Excel...)
- Colonnes/clés attendues
- Éventuels graphiques ou tableaux de restitution mentionnés dans le mémoire

## 6. Zones d'ombre / hypothèses à valider

Liste explicite de tout point où :

- Le mémoire est ambigu ou incomplet sur la méthodologie
- Tu as dû interpréter ou compléter un choix méthodologique
- Un choix de calibration n'est pas justifié explicitement dans le document

## 7. Suggestions de tests unitaires (sur données synthétiques)

Pour chaque étape critique de la section 4, propose un test simple avec des
données synthétiques inventées (input → output attendu, calculé à la main ou
déduit d'une propriété mathématique connue de la méthode), permettant de
vérifier que l'implémentation respecte la logique décrite — indépendamment
de toute donnée réelle du mémoire.
