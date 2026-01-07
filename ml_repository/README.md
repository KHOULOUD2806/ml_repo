# ML Repository - Real Estate Deduplication Pipeline

Machine Learning system for real estate listing deduplication using CLIP embeddings, CNN features, and ensemble models.

## Overview

This repository provides a complete ML pipeline for detecting duplicate real estate listings. It includes:

- **Feature Extraction**: CLIP embeddings and CNN-based features
- **Model Training**: CatBoost, XGBoost, and ensemble models
- **Label Studio Integration**: Complete workflow for manual labeling and annotation
- **Model Registry**: Versioned model storage and management on S3
- **Training Pipeline**: Automated training runs with metrics tracking

## Key Features

### Label Studio Integration
- Import pairs with metadata and images for manual labeling
- Display all listing images directly in Label Studio interface
- Export annotations and merge with training datasets
- Complete workflow: import → label → export → save to S3

### Model Training
- Multiple model types: CatBoost, XGBoost, Voting Ensemble, CNN
- Automated training pipeline with S3 integration
- Model versioning and registry management
- Training run tracking and comparison

### Data Management
- S3-based storage for datasets, models, and embeddings
- Versioned datasets with metadata
- Migration tools for legacy data formats

## Project Structure

```
ml_repository/
├── cli/                    # Command-line interface
├── data/                   # Data processing and labeling
│   ├── labeling/          # Label Studio integration
│   └── preparation.py     # Data preparation utilities
├── models/                 # ML models and training
│   ├── catboost/          # CatBoost implementation
│   ├── xgboost/           # XGBoost implementation
│   ├── cnn/               # CNN models
│   └── registry/          # Model registry
├── training/               # Training pipeline
├── features/               # Feature extraction (CLIP, CNN)
├── scripts/                # Utility scripts
└── utils/                  # Utilities (S3, logging, etc.)
```

## Installation

```bash
pip install -r requirements.txt
```

## Quick Start

### Label Studio Workflow

1. **Import pairs to Label Studio:**
```bash
python scripts/import_pairs_to_label_studio.py test_data/real_pairs_5.jsonl 11
```

2. **Complete workflow (import → label → export → save):**
```bash
python scripts/workflow_complete.py --import --export --save
```

### Training

```bash
# Via CLI
python -m cli train s3://bucket/deduplication/datasets/version_XXX/features.jsonl

# Or use training pipeline directly
python -m training.pipeline
```

### Model Registry

```bash
# List registered models
python -m cli registry list

# Compare model versions
python -m cli registry compare version1 version2
```

## Configuration

- **S3 Prefix**: `deduplication` (configurable in `configs/default.yaml`)
- **Label Studio**: Default URL `http://label-studio.roam-ai-internal.com`
- Environment variables for S3 credentials required

## Documentation

- [Strategy for 96% Accuracy](docs/STRATEGY_96_PERCENT_ACCURACY.md)

## License

Internal project for The-Roam-AI organization.

