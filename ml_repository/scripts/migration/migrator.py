"""
Main migration orchestrator
"""
import json
from pathlib import Path
from datetime import datetime
from typing import List, Dict
from utils.s3_utils import S3Client
from utils.logging_utils import setup_logger
from scripts.migration.embeddings_extractor import extract_and_store_embeddings
from scripts.migration.features_cleaner import create_features_without_embeddings

logger = setup_logger("migrate_features", level="INFO")


def _load_features(features_file: str) -> List[Dict]:
    """Load features from JSON file"""
    logger.info("\n[INFO] Chargement des features...")
    try:
        with open(features_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        if isinstance(data, dict) and "features" in data:
            features = data["features"]
        elif isinstance(data, list):
            features = data
        else:
            logger.error("[ERROR] Format de fichier non reconnu")
            return None
        
        logger.info(f"  [OK] {len(features)} features chargées")
        return features
    except Exception as e:
        logger.error(f"  [ERROR] Erreur lors du chargement: {e}")
        return None


def migrate_features_to_s3(
    features_file: str,
    s3_prefix: str = "deduplication",
    create_version: bool = True
) -> str:
    """Migrate features file with embeddings to S3"""
    logger.info("=" * 60)
    logger.info(f"Migration des features: {features_file}")
    logger.info("=" * 60)
    
    features = _load_features(features_file)
    if not features:
        return None
    
    version = f"version_{datetime.now().strftime('%Y%m%dT%H%M%SZ')}"
    timestamp = datetime.now().strftime("%Y%m%dT%H%M%SZ")
    logger.info(f"\n[INFO] Version: {version}")
    
    s3_client = S3Client()
    
    embeddings_paths = extract_and_store_embeddings(
        features, s3_client, s3_prefix=f"{s3_prefix}/listings", timestamp=timestamp
    )
    
    features_clean = create_features_without_embeddings(features, embeddings_paths)
    
    logger.info(f"\n[INFO] Upload des features vers S3...")
    features_path = f"{s3_prefix}/datasets/{version}/features.jsonl"
    
    if s3_client.upload_jsonl(features_clean, features_path):
        logger.info(f"  [OK] Features uploadées: {features_path}")
    else:
        logger.error(f"  [ERROR] Erreur lors de l'upload des features")
        return None
    
    logger.info(f"\n[INFO] Création des métadonnées...")
    metadata = {
        "version": version,
        "creation_time": datetime.now().isoformat(),
        "source_file": Path(features_file).name,
        "total_features": len(features_clean),
        "unique_listings": len(embeddings_paths),
        "embeddings_stored": len(embeddings_paths),
        "timestamp": timestamp
    }
    
    metadata_path = f"{s3_prefix}/datasets/{version}/metadata.json"
    if s3_client.upload_json(metadata, metadata_path):
        logger.info(f"  [OK] Métadonnées uploadées: {metadata_path}")
    else:
        logger.error(f"  [ERROR] Erreur lors de l'upload des métadonnées")
        return None
    
    logger.info("\n" + "=" * 60)
    logger.info("[SUCCESS] Migration terminée avec succès!")
    logger.info("=" * 60)
    logger.info(f"Version: {version}")
    logger.info(f"Features: {s3_prefix}/datasets/{version}/features.jsonl")
    logger.info(f"Embeddings: {s3_prefix}/listings/")
    logger.info(f"Total listings avec embeddings: {len(embeddings_paths)}")
    
    return version

