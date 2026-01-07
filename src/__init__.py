# -*- coding: utf-8 -*-
"""
Package principal pour le projet de détection de doublons immobiliers
Architecture OOP modulaire
"""

__version__ = "1.0.0"

# Configuration
from .config import (
    S3Config,
    QdrantConfig,
    CLIPConfig,
    PathConfig,
    ProjectConfig,
    config
)

# Base classes
from .base import (
    BaseProcessor,
    DataLoader,
    DataSaver,
    StepProcessor
)

# Data preparation
from .data_preparation import (
    MetadataExtractor,
    ImageLoader,
    DatasetBuilder
)

# Candidate generation
from .candidate_generation import (
    CandidateGenerator,
    CandidateCSVExporter
)

# Feature extraction
from .feature_extraction import (
    CLIPExtractor,
    CLIPFeatureBuilder,
    CLIPFeatureSaver
)

# Data merging
from .data_merging import (
    DataMerger,
    DatasetMerger
)

# Training
from .training import (
    FeatureExtractor,
    ModelTrainer
)

# Pipeline
from .pipeline import (
    Pipeline,
    PipelineStep
)

__all__ = [
    # Config
    'S3Config',
    'QdrantConfig',
    'CLIPConfig',
    'PathConfig',
    'ProjectConfig',
    'config',
    # Base
    'BaseProcessor',
    'DataLoader',
    'DataSaver',
    'StepProcessor',
    # Data preparation
    'MetadataExtractor',
    'ImageLoader',
    'DatasetBuilder',
    # Candidate generation
    'CandidateGenerator',
    'CandidateCSVExporter',
    # Feature extraction
    'CLIPExtractor',
    'CLIPFeatureBuilder',
    'CLIPFeatureSaver',
    # Data merging
    'DataMerger',
    'DatasetMerger',
    # Training
    'FeatureExtractor',
    'ModelTrainer',
    # Pipeline
    'Pipeline',
    'PipelineStep',
]

