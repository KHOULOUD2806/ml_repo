"""
Feature cleaning utilities - remove embeddings and add S3 pointers
"""
from typing import Dict, List
from utils.logging_utils import setup_logger

logger = setup_logger("migrate_features", level="INFO")


def create_features_without_embeddings(
    features: List[Dict],
    embeddings_paths: Dict[str, str]
) -> List[Dict]:
    """Create features without embeddings, with S3 pointers"""
    logger.info(f"\n[INFO] Création des features sans embeddings...")
    
    features_clean = []
    for feat in features:
        feat_clean = {k: v for k, v in feat.items() if k not in ["embeddings_a", "embeddings_b"]}
        
        listing_a_id = feat.get("listing_a_id", "")
        listing_b_id = feat.get("listing_b_id", "")
        
        if listing_a_id and listing_a_id in embeddings_paths:
            feat_clean["embeddings_a_s3_path"] = embeddings_paths[listing_a_id]
            feat_clean["num_images_a"] = feat.get("num_images_a", 0)
        
        if listing_b_id and listing_b_id in embeddings_paths:
            feat_clean["embeddings_b_s3_path"] = embeddings_paths[listing_b_id]
            feat_clean["num_images_b"] = feat.get("num_images_b", 0)
        
        features_clean.append(feat_clean)
    
    logger.info(f"  [OK] {len(features_clean)} features créées")
    return features_clean

