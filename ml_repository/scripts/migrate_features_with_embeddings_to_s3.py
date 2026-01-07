#!/usr/bin/env python3
"""
Script pour migrer un fichier features avec embeddings vers S3
- Extrait les embeddings et les stocke par listing dans S3
- Crée les features sans embeddings (avec pointeurs vers S3)
"""
import sys
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from scripts.migration.migrator import migrate_features_to_s3
from utils.logging_utils import setup_logger

logger = setup_logger("migrate_features", level="INFO")


def main():
    """Fonction principale"""
    parser = argparse.ArgumentParser(
        description="Migrer un fichier features avec embeddings vers S3"
    )
    
    parser.add_argument(
        "features_file",
        type=str,
        help="Chemin vers le fichier features JSON"
    )
    
    parser.add_argument(
        "--s3-prefix",
        type=str,
        default="deduplication",
        help="Préfixe S3 (default: deduplication)"
    )
    
    args = parser.parse_args()
    
    if not Path(args.features_file).exists():
        logger.error(f"[ERROR] Fichier non trouvé: {args.features_file}")
        return
    
    version = migrate_features_to_s3(args.features_file, args.s3_prefix)
    
    if version:
        logger.info(f"\n[SUCCESS] Migration réussie! Version: {version}")
    else:
        logger.error("\n[ERROR] Migration échouée")


if __name__ == "__main__":
    main()

