# Analyse de sentiment d'avis de films (Allociné)

> Du modèle classique au Transformer : TF-IDF → LSTM → CamemBERT

**Objectif.** Classer des avis de films français en « positif » ou « négatif », puis mesurer ce que le deep learning apporte par rapport à un modèle de référence simple.

**Critère de réussite.** Accuracy ≥ 85 %, et une question de fond : le Transformer apporte-t-il assez de gain pour justifier son coût de calcul ?

---

## Données

- **Source** : Allociné, via Hugging Face — <https://huggingface.co/datasets/tblard/allocine> (160 000 avis en entraînement, 20 000 en validation, 20 000 en test).
- **Chargement** : `load_dataset("tblard/allocine")` (le nom complet `propriétaire/nom` est exigé par les versions récentes de la bibliothèque).
- **Entraînement** : échantillon équilibré de 20 000 avis (10 000 positifs, 10 000 négatifs), tirage aléatoire avec graine 42.
- **Test** : 5 000 avis tirés au hasard dans le jeu de test d'origine (2 591 négatifs, 2 409 positifs). **Le même jeu de test est utilisé pour les trois modèles.**
- **Validation (LSTM)** : 10 % du jeu d'entraînement (2 000 avis), utilisés pour l'arrêt anticipé. Le jeu de test n'est jamais utilisé pour entraîner ni pour régler un modèle.
- Les données ne sont pas versionnées : elles se téléchargent automatiquement (voir `data/`).

## Modèles

| # | Modèle | Détails |
|---|---|---|
| 1 | **TF-IDF + régression logistique** (référence) | 20 000 caractéristiques, unigrammes et bigrammes ; vectoriseur ajusté sur l'entraînement uniquement (pas de fuite de données) |
| 2 | **Embedding + LSTM** | Embedding(20 000, 128) → LSTM(64) → couche linéaire ; séquences de 200 mots ; arrêt anticipé (patience 2) sur la perte de validation |
| 3 | **CamemBERT** (`camembert-base`) | Fine-tuning sur 5 000 avis équilibrés ; 3 époques, batch 16, taux d'apprentissage 2e-5, 256 tokens maximum, fp16 |

**Prétraitement** (TF-IDF et LSTM) : minuscules, suppression des balises HTML, de la ponctuation et des chiffres. Les négations (« ne », « pas », « jamais »…) sont conservées. CamemBERT reçoit le texte brut.

## Résultats

Tous les modèles sont évalués sur les mêmes 5 000 avis de test.

| Modèle | Accuracy | F1-score | Temps d'entraînement | Paramètres |
|---|---|---|---|---|
| TF-IDF + LogReg | 91,42 % | 91,10 % | ≈ 7 s | 20 001 |
| Embedding + LSTM | 87,20 ± 1,00 % | 86,51 ± 1,04 % | ≈ 11 s | 2 609 729 |
| CamemBERT | ≈ 95,5 % | ≈ 95,4 % | ≈ 6 min | 110 623 490 |

*TF-IDF est déterministe. Le LSTM est donné en moyenne ± écart-type sur 5 graines. CamemBERT résulte de plusieurs exécutions (accuracy de 95,52 à 95,58 %). Les temps varient légèrement d'une exécution à l'autre.*

![Matrices de confusion des trois modèles](results/matrices_confusion.png)

*Matrices de confusion d'une seule exécution. Pour le LSTM, cette exécution donne 86,08 %, ce qui se situe dans la plage observée (85,86 à 88,18 %) autour de la moyenne de 87,20 %.*

## Principaux enseignements

- **Classement stable** sur toutes les exécutions : CamemBERT > TF-IDF > LSTM.
- **La référence est déjà très solide** : le TF-IDF dépasse l'objectif de 85 % en quelques secondes.
- **Le LSTM fait moins bien que la référence**, malgré environ 130 fois plus de paramètres. Hypothèse (non testée) : trop peu de données pour apprendre des représentations de mots depuis zéro.
- **CamemBERT apporte environ +4 points** d'accuracy et réduit presque de moitié le nombre d'erreurs (≈ 429 → ≈ 222 sur 5 000 avis), pour un temps d'entraînement 50 à 60 fois plus long et environ 5 500 fois plus de paramètres. Il a pourtant vu quatre fois moins d'avis que le modèle de référence, grâce à son pré-entraînement.
- **Erreurs typiques** : la double négation (« Ce n'est pas un mauvais film ») et l'ironie (« Bravo, deux heures de ma vie perdues, merci pour ce grand moment de cinéma ») sont ratées par les trois modèles dans les deux exécutions testées. L'argot (« Franchement c'est abusé, un truc de ouf, chapeau ») a trompé TF-IDF et CamemBERT dans les deux exécutions.
- **Longueur des avis** : la précision du LSTM baisse sur les avis longs (≈ 88 % / 87 % / 83 % pour les avis courts, moyens et longs, une exécution), alors que celles de TF-IDF et de CamemBERT restent stables.

## Limites

- Un seul échantillon d'entraînement et un seul jeu de test ; les résultats varient d'une exécution à l'autre (environ ±1 point pour le LSTM).
- CamemBERT est entraîné sur 5 000 avis seulement : la comparaison n'est pas à données égales.
- Le test de phrases pièges (10 phrases) est indicatif et ne permet pas de classer les modèles ; certains labels y sont discutables.
- Pas de réglage poussé des hyperparamètres.

## Installation et lancement

**Sur Kaggle** (recommandé) : ouvrir le [notebook](https://www.kaggle.com/code/lallaaichaely/analyse-de-sentiment-d-avis-de-films), cliquer sur *Copy & Edit*, activer le GPU et Internet (panneau *Session options*), puis *Run All* (CamemBERT prend environ 6 minutes).

**En local** :

```bash
git clone https://github.com/LallaAichaEly/sentiment-analysis-allocine.git
cd sentiment-analysis-allocine
pip install -r requirements.txt
jupyter notebook notebooks/
```

Un GPU est recommandé pour le fine-tuning de CamemBERT.

## Structure du dépôt

```
data/         instructions de téléchargement (aucun gros fichier)
notebooks/    notebook complet : exploration, modèles, comparaison
results/      figures et métriques
README.md
requirements.txt
```

## Auteur

Lalla Aïcha Moussa Ely — Module Deep Learning, Master Big Data & Data Science, Mediterranean Institute of Tunisia (MIT), Tunisie — Encadrant : Dr. Dridi Ameni
