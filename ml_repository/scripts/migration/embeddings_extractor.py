"""
Embedding extraction and storage utilities
"""
from typing import Dict, List, Set
from collections import defaultdict
from datetime import datetime
import numpy as np
from utils.s3_utils import S3Client
from utils.logging_utils import setup_logger

logger = setup_logger("migrate_features", level="INFO")


def extract_unique_listings(features: List[Dict]) -> Set[str]:
    """Extract all unique listing IDs from features"""
    unique_listings = set()
    for feat in features:
        listing_a_id = feat.get("listing_a_id", "")
        listing_b_id = feat.get("listing_b_id", "")
        if listing_a_id:
            unique_listings.add(listing_a_id)
        if listing_b_id:
            unique_listings.add(listing_b_id)
    return unique_listings


def extract_and_store_embeddings(
    features: List[Dict],
    s3_client: S3Client,
    s3_prefix: str = "deduplication/listings",
    timestamp: str = None
) -> Dict[str, str]:
    """Extract embeddings from features and store by listing in S3"""
    if timestamp is None:
        timestamp = datetime.now().strftime("%Y%m%dT%H%M%SZ")
    
    logger.info(f"\n[INFO] Extraction et stockage des embeddings...")
    logger.info(f"  Timestamp: {timestamp}")
    
    unique_listings = extract_unique_listings(features)
    logger.info(f"  Listings uniques: {len(unique_listings)}")
    
    # Organize embeddings by listing
    listings_embeddings = defaultdict(lambda: {"embeddings": [], "metadata": {}})
    
    logger.info(f"\n[INFO] Organisation des embeddings par listing...")
    for feat in features:
        listing_a_id = feat.get("listing_a_id", "")
        listing_b_id = feat.get("listing_b_id", "")
        
        if listing_a_id and "embeddings_a" in feat:
            embeddings_a = feat.get("embeddings_a", [])
            if embeddings_a:
                listings_embeddings[listing_a_id]["embeddings"] = embeddings_a
                listings_embeddings[listing_a_id]["metadata"] = {
                    "num_images": len(embeddings_a),
                    "embedding_dim": len(embeddings_a[0]) if embeddings_a else 512
                }
        
        if listing_b_id and "embeddings_b" in feat:
            embeddings_b = feat.get("embeddings_b", [])
            if embeddings_b:
                listings_embeddings[listing_b_id]["embeddings"] = embeddings_b
                listings_embeddings[listing_b_id]["metadata"] = {
                    "num_images": len(embeddings_b),
                    "embedding_dim": len(embeddings_b[0]) if embeddings_b else 512
                }
    
    logger.info(f"  Listings avec embeddings: {len(listings_embeddings)}")
    
    # Store embeddings in S3
    logger.info(f"\n[INFO] Stockage des embeddings dans S3...")
    embeddings_paths = {}
    stored_count = 0
    skipped_count = 0
    
    for listing_id, data in listings_embeddings.items():
        embeddings = data["embeddings"]
        metadata = data["metadata"]
        
        s3_path = f"{s3_prefix}/{listing_id}/data_{timestamp}/clip_embeddings.npy"
        if s3_client.exists(s3_path):
            logger.debug(f"  [SKIP] Embeddings déjà existants: {listing_id}")
            embeddings_paths[listing_id] = s3_path
            skipped_count += 1
            continue
        
        try:
            embeddings_array = np.array(embeddings, dtype=np.float32)
            
            if s3_client.upload_npy(embeddings_array, s3_path):
                embeddings_paths[listing_id] = s3_path
                stored_count += 1
                
                metadata_path = f"{s3_prefix}/{listing_id}/data_{timestamp}/metadata.json"
                metadata_data = {
                    "listing_id": listing_id,
                    "timestamp": timestamp,
                    "num_images": metadata["num_images"],
                    "embedding_dim": metadata["embedding_dim"],
                    "embeddings_path": s3_path
                }
                s3_client.upload_json(metadata_data, metadata_path)
                
                if stored_count % 100 == 0:
                    logger.info(f"  Stocké {stored_count} listings...")
            else:
                logger.warning(f"  [WARN] Erreur lors du stockage: {listing_id}")
        except Exception as e:
            logger.error(f"  [ERROR] Erreur pour {listing_id}: {e}")
    
    logger.info(f"\n[OK] Embeddings stockés:")
    logger.info(f"  Nouveaux: {stored_count}")
    logger.info(f"  Déjà existants: {skipped_count}")
    logger.info(f"  Total: {len(embeddings_paths)}")
    
    return embeddings_paths

