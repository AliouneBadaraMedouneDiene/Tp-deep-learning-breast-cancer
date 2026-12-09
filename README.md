# Du neurone artificiel au réseau multicouche : classification de tumeurs mammaires

TP n°1 de Deep Learning, École Supérieure Polytechnique (ESP), Université Cheikh Anta Diop de Dakar (UCAD).
Enseignant : Dr Moustapha MBAYE. Année académique 2026-2027.

> **Avertissement.** Ce travail a un but pédagogique : comprendre les méthodes d'apprentissage.
> Ce n'est pas un outil médical et ses performances n'ont pas été validées sur une population clinique indépendante.

## Objectif

Classer des tumeurs mammaires en **bénigne** ou **maligne** à partir de 30 mesures extraites d'images de noyaux cellulaires,
avec un perceptron multicouche (MLP) implémenté de deux façons :

- **PyTorch** : boucle d'entraînement écrite à la main (propagation, perte, rétropropagation, mise à jour) ;
- **Keras** : même architecture avec l'API de haut niveau (`compile` / `fit`).

## Jeu de données

Breast Cancer Wisconsin (Diagnostic), WDBC, UCI Machine Learning Repository
(Wolberg, Mangasarian, Street et Street, 1993, doi:10.24432/C5DW2B).

- 569 observations : 357 bénignes (B), 212 malignes (M) ;
- 30 variables explicatives, 1 étiquette `diagnosis` ;
- aucune valeur manquante ;
- l'identifiant patient d'origine est supprimé (il n'a pas de sens prédictif).

Le fichier `data/breast_cancer_wdbc.csv` est dérivé de `wdbc.data` : en-tête ajouté, colonne ID retirée.

## Protocole expérimental

- Découpage **stratifié** 60 / 20 / 20 (`random_state=42`) : TRAIN 341, DEV 114, TEST 114 observations, ensembles disjoints.
- Standardisation : moyenne et écart-type calculés **uniquement sur TRAIN**, puis appliqués à DEV et TEST (pas de fuite de données).
- TEST n'est utilisé qu'une seule fois, pour l'évaluation finale.
- Encodage de la cible : B = 0, M = 1 (classe positive = maligne).

## Modèle

Architecture **30 → 16 → 8 → 1** (641 paramètres), activation ReLU sur les couches cachées.

| Élément | PyTorch | Keras |
|---|---|---|
| Sortie du réseau | logit | sigmoïde (probabilité) |
| Perte | `BCEWithLogitsLoss` | `BinaryCrossentropy` |
| Optimiseur | Adam, lr = 1e-3 | Adam, lr = 1e-3 |
| Mini-batch / époques | 32 / 75 | 32 / 75 |

## Résultats sur TEST (114 observations, dont 42 malignes)

| Framework | Accuracy | Précision (M) | Rappel (M) | F1 (M) | AUC-ROC |
|---|---|---|---|---|---|
| PyTorch | 0,974 | 1,000 | 0,929 | 0,963 | 0,993 |
| Keras | 0,974 | 1,000 | 0,929 | 0,963 | 0,990 |

Matrice de confusion (identique pour les deux modèles) :

| | Prédit bénigne | Prédit maligne |
|---|---|---|
| **Réel bénigne** | 72 | 0 |
| **Réel maligne** | 3 | 39 |

Les trois faux négatifs (indices 190, 205 et 73 du jeu de données) sont les mêmes dans les deux implémentations.

Ces valeurs proviennent d'une exécution, avec un seul découpage et une seule initialisation. Elles peuvent varier légèrement
selon les versions des bibliothèques. Elles ne constituent ni une garantie de performance, ni un classement des frameworks.

## Structure du dépôt

```
.
├── data/
│   └── breast_cancer_wdbc.csv
├── notebooks/
│   ├── 01_pytorch.ipynb
│   └── 02_keras.ipynb
├── figures/
├── report/
│   └── compte_rendu.pdf
├── requirements.txt
└── README.md
```

## Exécution

### Sur Google Colab

1. Importer un notebook de `notebooks/` dans https://colab.research.google.com/.
2. Importer `data/breast_cancer_wdbc.csv` dans l'environnement de la session.
3. Exécuter les cellules dans l'ordre.

### En local

```bash
git clone https://github.com/AliouneBadaraMedouneDiene/Tp-deep-learning-breast-cancer.git
cd Tp-deep-learning-breast-cancer
python -m venv .venv
source .venv/bin/activate        # Windows : .venv\Scripts\activate
pip install -r requirements.txt
pip install notebook             # si Jupyter n'est pas déjà installé
jupyter notebook
```

Le CPU suffit. Pour utiliser PyTorch comme backend de Keras, définir `KERAS_BACKEND=torch` avant d'importer `keras`.

## Référence

Wolberg, W., Mangasarian, O., Street, N. et Street, W. (1993). *Breast Cancer Wisconsin (Diagnostic)* [jeu de données].
UCI Machine Learning Repository. https://doi.org/10.24432/C5DW2B