# -*- coding: utf-8 -*-
"""
Configuration centralisée pour le projet
"""
import os
from typing import Optional
from dataclasses import dataclass


@dataclass
class S3Config:
    """Configuration S3"""
    endpoint_url: str = os.getenv('ENDPOINT_URL', 'https://p3i6.fra.idrivee2-26.com')
    access_key_id: str = os.getenv('ACCESS_KEY_ID', '8WnCTirsh2NuPPqf9U0c')
    secret_access_key: str = os.getenv('SECRET_ACCESS_KEY', 'zF798XMXcQouOJI51EQadAXO9FeOrKjNC0iqGu1x')
    bucket: str = "vone-staging"


@dataclass
class QdrantConfig:
    """Configuration Qdrant"""
    url: str = "https://373b68c9-a30c-420a-9eb9-685f232c210d.eu-west-1-0.aws.cloud.qdrant.io:6333"
    api_key: str = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJhY2Nlc3MiOiJtIn0.g-czuvP_FZnjVzLc7uBsegXjbeLYSqzmuZL2qmvb7xc"
    collection_name: str = "clip_image_retrieval"


@dataclass
class CLIPConfig:
    """Configuration CLIP"""
    model_name: str = "ViT-B/32"
    embedding_dim: int = 512
    max_images_per_listing: int = 30
    batch_size: int = 64
    device: Optional[str] = None  # Auto-detect if None


@dataclass
class PathConfig:
    """Configuration des chemins de fichiers"""
    # Répertoires
    real_estate_records_dir: str = "real_estate_records"
    output_dir: str = "output"
    
    # Fichiers de données
    dataset_file: str = "dataset.json"
    features_clip_file: str = "features_clip_individual.json"
    
    # Fichiers CSV
    validation_csv: str = "validation_table_different_sources.csv"
    candidates_csv: str = "same_house_candidates_table.csv"
    
    # Fichiers de cache
    metadata_cache: str = "metadata_cache.json"
    embeddings_cache: str = "clip_embeddings_individual_cache.json"
    listings_cache: str = "listings_cache.json"


@dataclass
class ProjectConfig:
    """Configuration complète du projet"""
    s3: S3Config = None
    qdrant: QdrantConfig = None
    clip: CLIPConfig = None
    paths: PathConfig = None
    
    def __post_init__(self):
        if self.s3 is None:
            self.s3 = S3Config()
        if self.qdrant is None:
            self.qdrant = QdrantConfig()
        if self.clip is None:
            self.clip = CLIPConfig()
        if self.paths is None:
            self.paths = PathConfig()


# Instance globale de configuration
config = ProjectConfig()

