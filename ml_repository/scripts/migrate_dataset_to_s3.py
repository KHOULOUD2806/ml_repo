#!/usr/bin/env python3
"""
Script pour migrer un dataset JSON local vers S3 au format JSONL
"""
import sys
import json
import argparse
from pathlib import Path
from datetime import datetime
from typing import Dict, List

# Ajouter le répertoire racine au path
sys.path.insert(0, str(Path(__file__).parent.parent))

from utils.s3_utils import S3Client
from utils.logging_utils import setup_logger
from utils.validators import validate_dataset

logger = setup_logger("migrate_dataset", level="INFO")


def convert_json_to_jsonl(dataset: Dict) -> List[Dict]:
    """
    Convertit un dataset JSON en format JSONL (une paire par ligne)
    
    Args:
        dataset: Dataset au format JSON avec clé 'pairs'
    
    Returns:
        Liste de dictionnaires (une paire par élément)
    """
    pairs = dataset.get("pairs", [])
    
    jsonl_data = []
    for pair in pairs:
        # Extraire seulement les IDs et le label pour le JSONL
        listing_a_id = pair.get("listing_a", {}).get("listing_id", "")
        listing_b_id = pair.get("listing_b", {}).get("listing_id", "")
        label = pair.get("label", "")
        
        # Convertir label en numérique si nécessaire
        label_map = {"duplicate": 0, "same_house": 1, "none": 2}
        label_numeric = label_map.get(label, -1)
        
        jsonl_entry = {
            "id_a": listing_a_id,
            "id_b": listing_b_id,
            "label": label_numeric,
            "label_text": label,
            "schema_version": "v1",
            "creation_time": datetime.now().isoformat(),
            "origin": "migration"
        }
        
        jsonl_data.append(jsonl_entry)
    
    return jsonl_data


def extract_metadata(dataset: Dict, source_file: str) -> Dict:
    """
    Extrait les métadonnées du dataset
    
    Args:
        dataset: Dataset complet
        source_file: Nom du fichier source
    
    Returns:
        Dictionnaire de métadonnées
    """
    pairs = dataset.get("pairs", [])
    
    # Compter les labels
    label_counts = {"duplicate": 0, "same_house": 0, "none": 0}
    for pair in pairs:
        label = pair.get("label", "")
        if label in label_counts:
            label_counts[label] += 1
    
    # Extraire listing IDs uniques
    unique_listings = set()
    for pair in pairs:
        listing_a_id = pair.get("listing_a", {}).get("listing_id")
        listing_b_id = pair.get("listing_b", {}).get("listing_id")
        if listing_a_id:
            unique_listings.add(listing_a_id)
        if listing_b_id:
            unique_listings.add(listing_b_id)
    
    metadata = {
        "version": f"version_{datetime.now().strftime('%Y%m%dT%H%M%SZ')}",
        "creation_time": datetime.now().isoformat(),
        "total_pairs": len(pairs),
        "unique_listings": len(unique_listings),
        "label_distribution": label_counts,
        "validation_rules": {
            "deduplication": True,
            "conflict_resolution": "latest_wins"
        },
        "provenance": {
            "source_file": source_file,
            "migration_script": "migrate_dataset_to_s3.py",
            "migration_time": datetime.now().isoformat()
        }
    }
    
    return metadata


def migrate_dataset(
    local_file: str,
    s3_prefix: str = "deduplication/datasets",
    create_version: bool = True
) -> str:
    """
    Migre un dataset local vers S3
    
    Args:
        local_file: Chemin vers le fichier JSON local
        s3_prefix: Préfixe S3 pour les datasets
        create_version: Créer une nouvelle version ou utiliser timestamp
    
    Returns:
        Version créée (ex: "version_20250115T103000Z")
    """
    logger.info("=" * 60)
    logger.info(f"Migration du dataset: {local_file}")
    logger.info("=" * 60)
    
    # 1. Charger le dataset local
    logger.info("\n📂 Chargement du dataset local...")
    try:
        with open(local_file, 'r', encoding='utf-8') as f:
            dataset = json.load(f)
        logger.info(f"   ✅ Dataset chargé: {len(dataset.get('pairs', []))} paires")
    except Exception as e:
        logger.error(f"   ❌ Erreur lors du chargement: {e}")
        return None
    
    # 2. Valider le dataset
    logger.info("\n✅ Validation du dataset...")
    is_valid, error = validate_dataset(dataset)
    if not is_valid:
        logger.error(f"   ❌ Dataset invalide: {error}")
        return None
    logger.info("   ✅ Dataset valide")
    
    # 3. Créer version
    if create_version:
        version = f"version_{datetime.now().strftime('%Y%m%dT%H%M%SZ')}"
    else:
        # Extraire version depuis nom de fichier ou utiliser timestamp
        version = f"version_{datetime.now().strftime('%Y%m%dT%H%M%SZ')}"
    
    logger.info(f"\n📦 Version: {version}")
    
    # 4. Convertir en JSONL
    logger.info("\n🔄 Conversion JSON → JSONL...")
    jsonl_data = convert_json_to_jsonl(dataset)
    logger.info(f"   ✅ {len(jsonl_data)} paires converties")
    
    # 5. Extraire métadonnées
    logger.info("\n📊 Extraction des métadonnées...")
    metadata = extract_metadata(dataset, Path(local_file).name)
    logger.info(f"   ✅ Métadonnées extraites")
    logger.info(f"      - Total paires: {metadata['total_pairs']}")
    logger.info(f"      - Listings uniques: {metadata['unique_listings']}")
    logger.info(f"      - Distribution labels: {metadata['label_distribution']}")
    
    # 6. Upload vers S3
    logger.info(f"\n📤 Upload vers S3...")
    s3_client = S3Client()
    
    # Upload JSONL
    pairs_path = f"{s3_prefix}/{version}/pairs.jsonl"
    if s3_client.upload_jsonl(jsonl_data, pairs_path):
        logger.info(f"   ✅ Pairs uploadées: {pairs_path}")
    else:
        logger.error(f"   ❌ Erreur lors de l'upload des pairs")
        return None
    
    # Upload metadata
    metadata_path = f"{s3_prefix}/{version}/metadata.json"
    if s3_client.upload_json(metadata, metadata_path):
        logger.info(f"   ✅ Métadonnées uploadées: {metadata_path}")
    else:
        logger.error(f"   ❌ Erreur lors de l'upload des métadonnées")
        return None
    
    logger.info("\n" + "=" * 60)
    logger.info("✅ Migration terminée avec succès!")
    logger.info("=" * 60)
    logger.info(f"Version créée: {version}")
    logger.info(f"S3 Path: {s3_prefix}/{version}/")
    
    return version


def main():
    """Fonction principale"""
    parser = argparse.ArgumentParser(
        description="Migrer un dataset JSON local vers S3"
    )
    
    parser.add_argument(
        "dataset_file",
        type=str,
        help="Chemin vers le fichier dataset JSON local"
    )
    
    parser.add_argument(
        "--s3-prefix",
        type=str,
        default="deduplication/datasets",
        help="Préfixe S3 pour les datasets (default: deduplication/datasets)"
    )
    
    parser.add_argument(
        "--no-version",
        action="store_true",
        help="Ne pas créer de nouvelle version (utiliser timestamp existant)"
    )
    
    args = parser.parse_args()
    
    # Vérifier que le fichier existe
    if not Path(args.dataset_file).exists():
        logger.error(f"❌ Fichier non trouvé: {args.dataset_file}")
        return
    
    # Migrer
    version = migrate_dataset(
        args.dataset_file,
        args.s3_prefix,
        create_version=not args.no_version
    )
    
    if version:
        logger.info(f"\n🎉 Migration réussie! Version: {version}")
    else:
        logger.error("\n❌ Migration échouée")


if __name__ == "__main__":
    main()

