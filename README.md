# Classification multimodale de produits e-commerce — Rakuten France

Rattrapage MD5 — modules **B1 (Computer Vision : ViT)** et **B2 (NLP)**.
Objectif : prédire le code de type de produit (`prdtypecode`, 27 classes) d'une annonce à partir de
son **image seule** (B1) ou de son **texte seul** (B2).

| Module | Baseline | Modèle principal | Rapport |
|---|---|---|---|
| B1 | ResNet-50 (`microsoft/resnet-50`) fine-tuné | ViT-B/16 (`google/vit-base-patch16-224`) fine-tuné | `reports/B1_rapport_vision.pdf` |
| B2 | TF-IDF mots + caractères, modèle linéaire | CamemBERT (`almanach/camembert-base`) fine-tuné | `reports/B2_rapport_nlp.pdf` |

Métrique de référence : **F1-score pondéré** sur le test, avec accuracy, F1 par classe et matrice de confusion.

### Résultats (test, 4 500 produits, même découpage pour B1 et B2)

| Module | Modèle | F1 pondéré | F1 macro | Accuracy |
|---|---|---|---|---|
| B1 | ResNet-50 (baseline) | 0,614 | 0,569 | 61,8 % |
| B1 | **ViT-B/16** | **0,662** | 0,617 | 66,7 % |
| B2 | TF-IDF + SVM linéaire (baseline) | 0,823 | 0,803 | 82,4 % |
| B2 | **CamemBERT** | **0,856** | 0,837 | 85,7 % |

Entraînements GPU sur NVIDIA T4 (Kaggle), une exécution par modèle, graine 42.

## Installation

```bash
python3 -m venv .venv && source .venv/bin/activate      # Python 3.10+
pip install -r requirements.txt
cp .env.example .env                                     # facultatif
```

## Données

Jeu *Rakuten France Multimodal Product Data Classification* (Challenge Data ENS, challenge n° 35),
**jeu d'entraînement étiqueté uniquement**. Voir [data/README.md](data/README.md) pour les fichiers à placer dans `data/raw/`.
Les données ne sont pas versionnées.

```bash
python -m src.data.prepare            # sous-échantillon stratifié + découpage + images 256 px
```

- Sous-échantillon **stratifié de 30 000 produits** (le sujet en exige au moins 20 000), graine 42.
- Découpage **stratifié 70 / 15 / 15** (train / validation / test), enregistré dans `data/processed/split.csv`.
  Ce fichier est **le même pour B1 et B2** : les deux modules sont évalués sur les mêmes produits de test.

## Reproduction

Toutes les valeurs (hyperparamètres, chemins) sont dans `configs/` ; aucune n'est codée en dur.

```bash
# B1 — vision (GPU recommandé)
python -m src.vision.train --model resnet50
python -m src.vision.train --model vit
python -m src.vision.errors --model vit          # 20 images mal classées
python -m src.vision.attention --n 8             # cartes d'attention (attention rollout)

# B2 — NLP
python -m src.nlp.baseline                       # TF-IDF + modèle linéaire (CPU, quelques minutes)
python -m src.nlp.train_transformer              # CamemBERT (GPU recommandé)
python -m src.nlp.errors --model camembert       # 20 textes mal classés

# Rapports PDF (nécessite Google Chrome / Chromium pour l'export)
python -m reports.build_b1 && python -m reports.build_b2
```

Test rapide sur un poste sans GPU : ajouter `--limit 300 --epochs 1 --batch-size 8 --workers 0` aux commandes d'entraînement (les valeurs par défaut sont dimensionnées pour un GPU et saturent la RAM d'un portable).

### Entraînement sur GPU Kaggle

Les modèles Transformers ont été entraînés sur un GPU Kaggle (le poste local n'a pas de GPU).
`bash kaggle/push.sh <utilisateur_kaggle>` publie deux jeux de données Kaggle **privés** (instantané du code
et données préparées), puis lance deux noyaux GPU ([kaggle/run_gpu.py](kaggle/run_gpu.py)) : `b1`
(ResNet-50, ViT, erreurs, attention) et `b2` (CamemBERT). Les sorties sont rapatriées avec
`kaggle kernels output <utilisateur>/rattrapage-b1 -p outputs/kaggle_b1` et copiées dans `outputs/`.
La baseline TF-IDF et l'analyse d'erreurs B2 tournent en local (CPU).

## Structure

```
configs/            hyperparamètres et chemins (data.yaml, vision.yaml, nlp.yaml)
src/data/           chargement, sous-échantillon et découpage stratifiés
src/common/         configuration, boucle d'entraînement, métriques
src/vision/         B1 : dataset image, entraînement, analyse d'erreurs, attention rollout
src/nlp/            B2 : prétraitement, baseline TF-IDF, CamemBERT, analyse d'erreurs
kaggle/             exécution sur GPU Kaggle
notebooks/          exploration des données
tests/              tests unitaires (pytest)
reports/            rapports PDF, figures et scripts de génération
```

## Tests

```bash
pytest -q && ruff check src tests
```

## Usage d'outils d'IA générative

Déclaré dans la fiche de rendu : Claude Code (Anthropic) et Codex CLI (OpenAI).
