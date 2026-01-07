# Architecture OOP du Projet

## Structure

```
src/
├── __init__.py              # Package principal
├── config.py                # Configuration centralisée
├── base.py                  # Classes de base (BaseProcessor, StepProcessor, etc.)
├── data_preparation.py      # Préparation des données (MetadataExtractor, ImageLoader, DatasetBuilder)
├── candidate_generation.py  # Génération de candidats (CandidateGenerator, CandidateCSVExporter)
├── feature_extraction.py    # Extraction features CLIP (CLIPExtractor, CLIPFeatureBuilder)
├── data_merging.py          # Fusion de données (DataMerger, DatasetMerger)
├── training.py              # Entraînement (FeatureExtractor, ModelTrainer)
└── pipeline.py              # Pipeline orchestrateur (Pipeline)
```

## Utilisation

### Pipeline complet

```python
from src.pipeline import Pipeline
from src.config import config

pipeline = Pipeline(config)

# Exécuter toutes les étapes
results = pipeline.run_full_pipeline(
    csv_path="validation_table_different_sources.csv",
    output_dir="output"
)
```

### Étape par étape

```python
# 1. Construire le dataset
dataset = pipeline.build_dataset_from_csv("data.csv", "output/dataset.json")

# 2. Générer des candidats
candidates = pipeline.generate_candidates(
    all_listings, existing_pairs, "output/candidates.csv"
)

# 3. Extraire les features CLIP
clip_results = pipeline.extract_clip_features(
    dataset, "output/features_clip.json", max_workers=1
)

# 4. Fusionner les données
merge_results = pipeline.merge_features(
    "output/features_clip.json", "output/new_features.json"
)

# 5. Entraîner le modèle
training_results = pipeline.train_model(
    "output/features_clip.json", "output/dataset.json"
)
```

### Via ligne de commande

```bash
# Pipeline complet
python main.py --step full --csv data.csv --output-dir output

# Une seule étape
python main.py --step extract_features --csv data.csv --output-dir output
```

## Migration depuis les anciens scripts

| Ancien script | Nouvelle classe |
|---------------|-----------------|
| `prepare_dataset.py` | `DatasetBuilder` |
| `create_same_house_candidates.py` | `CandidateGenerator` |
| `generate_more_same_house_candidates.py` | `CandidateGenerator` (strategy="enhanced") |
| `extract_clip_features_individual.py` | `CLIPExtractor` |
| `merge_new_clip_embeddings.py` | `DataMerger` |
| `run_full_pipeline.py` | `Pipeline.run_full_pipeline()` |
| `train_catboost_xgboost_ensemble_99pct.py` | `ModelTrainer` |

## Avantages de l'architecture OOP

1. **Modularité** : Chaque étape est une classe indépendante
2. **Réutilisabilité** : Facile d'ajouter de nouvelles données sans créer de nouveaux scripts
3. **Maintenabilité** : Code organisé et bien structuré
4. **Testabilité** : Chaque classe peut être testée indépendamment
5. **Configuration centralisée** : Toute la config dans `config.py`
6. **Logging unifié** : Tous les processeurs utilisent le même système de logging

