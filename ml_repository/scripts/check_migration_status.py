#!/usr/bin/env python3
"""
Script pour vérifier l'état de la migration des embeddings vers S3
"""
import sys
import json
import argparse
from pathlib import Path
from typing import Set, Dict, List

# Ajouter le répertoire racine au path
sys.path.insert(0, str(Path(__file__).parent.parent))

from utils.s3_utils import S3Client
from utils.logging_utils import setup_logger

logger = setup_logger("check_migration", level="INFO")


def extract_listings_from_features(features_file: str) -> Set[str]:
    """Extrait tous les listing IDs uniques d'un fichier features"""
    logger.info(f"Chargement de: {features_file}")
    
    try:
        with open(features_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        if isinstance(data, dict) and "features" in data:
            features = data["features"]
        elif isinstance(data, list):
            features = data
        else:
            logger.error("Format de fichier non reconnu")
            return set()
        
        unique_listings = set()
        for feat in features:
            listing_a_id = feat.get("listing_a_id", "")
            listing_b_id = feat.get("listing_b_id", "")
            if listing_a_id:
                unique_listings.add(listing_a_id)
            if listing_b_id:
                unique_listings.add(listing_b_id)
        
        logger.info(f"  Listings uniques trouvés: {len(unique_listings)}")
        return unique_listings
        
    except Exception as e:
        logger.error(f"  Erreur: {e}")
        return set()


def check_listings_in_s3(
    listing_ids: Set[str],
    s3_client: S3Client,
    s3_prefix: str = "deduplication/listings"
) -> Dict[str, bool]:
    """
    Vérifie quels listings ont déjà leurs embeddings dans S3
    
    Returns:
        Dict mapping listing_id -> exists_in_s3
    """
    logger.info(f"\nVérification des embeddings dans S3...")
    logger.info(f"  Préfixe: {s3_prefix}")
    
    # Lister tous les listings dans S3
    logger.info("  Liste des listings dans S3...")
    s3_listings = set()
    
    try:
        # Lister tous les dossiers listings/
        folders = s3_client.list_files(f"{s3_prefix}/")
        
        for folder_path in folders:
            # Extraire le listing_id du chemin
            # Format: deduplication/listings/listing_id/data_timestamp/
            parts = folder_path.split("/")
            if len(parts) >= 3 and parts[-2].startswith("data_"):
                listing_id = parts[-3]
                s3_listings.add(listing_id)
        
        logger.info(f"  Listings trouvés dans S3: {len(s3_listings)}")
        
    except Exception as e:
        logger.warning(f"  Erreur lors de la liste S3: {e}")
        logger.info("  Vérification individuelle...")
        
        # Vérifier individuellement (plus lent mais plus fiable)
        s3_listings = set()
        for listing_id in listing_ids:
            # Chercher n'importe quelle version
            test_path = f"{s3_prefix}/{listing_id}/"
            if s3_client.list_files(test_path):
                s3_listings.add(listing_id)
    
    # Créer mapping
    status = {}
    for listing_id in listing_ids:
        status[listing_id] = listing_id in s3_listings
    
    return status


def main():
    """Fonction principale"""
    parser = argparse.ArgumentParser(
        description="Vérifier l'état de la migration des embeddings"
    )
    
    parser.add_argument(
        "features_file",
        type=str,
        help="Fichier features JSON à vérifier"
    )
    
    parser.add_argument(
        "--s3-prefix",
        type=str,
        default="deduplication/listings",
        help="Préfixe S3 pour les listings (default: deduplication/listings)"
    )
    
    args = parser.parse_args()
    
    logger.info("=" * 60)
    logger.info("Vérification de l'état de la migration")
    logger.info("=" * 60)
    
    # 1. Extraire listings du fichier features
    listing_ids = extract_listings_from_features(args.features_file)
    
    if not listing_ids:
        logger.error("Aucun listing trouvé dans le fichier")
        return
    
    # 2. Vérifier dans S3
    s3_client = S3Client()
    status = check_listings_in_s3(listing_ids, s3_client, args.s3_prefix)
    
    # 3. Statistiques
    total = len(listing_ids)
    in_s3 = sum(1 for exists in status.values() if exists)
    missing = total - in_s3
    
    logger.info("\n" + "=" * 60)
    logger.info("RÉSUMÉ")
    logger.info("=" * 60)
    logger.info(f"Total listings dans le fichier: {total}")
    logger.info(f"Déjà dans S3: {in_s3} ({in_s3*100/total:.1f}%)")
    logger.info(f"Reste à migrer: {missing} ({missing*100/total:.1f}%)")
    
    if missing > 0:
        logger.info(f"\nListings à migrer:")
        missing_listings = [lid for lid, exists in status.items() if not exists]
        for i, listing_id in enumerate(missing_listings[:20], 1):
            logger.info(f"  {i}. {listing_id}")
        if len(missing_listings) > 20:
            logger.info(f"  ... et {len(missing_listings) - 20} autres")
    
    return {
        "total": total,
        "in_s3": in_s3,
        "missing": missing,
        "percentage_complete": (in_s3 / total * 100) if total > 0 else 0
    }


if __name__ == "__main__":
    main()

