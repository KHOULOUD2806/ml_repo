#!/usr/bin/env python3
"""
Script pour identifier le fichier JSON qui contient tous les embeddings CLIP
"""
import sys
import json
import argparse
from pathlib import Path
from typing import Dict, List

# Ajouter le répertoire racine au path
sys.path.insert(0, str(Path(__file__).parent.parent))

from utils.logging_utils import setup_logger

logger = setup_logger("identify_embeddings", level="INFO")


def analyze_file(file_path: str) -> Dict:
    """
    Analyse un fichier JSON pour identifier s'il contient des embeddings
    
    Returns:
        Dict avec statistiques du fichier
    """
    logger.info(f"\nAnalyse de: {file_path}")
    
    try:
        # Vérifier la taille du fichier
        file_size_mb = Path(file_path).stat().st_size / (1024 * 1024)
        logger.info(f"  Taille: {file_size_mb:.2f} MB")
        
        # Charger le fichier
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        stats = {
            "file_path": file_path,
            "file_size_mb": file_size_mb,
            "has_embeddings": False,
            "structure": None,
            "total_entries": 0,
            "entries_with_embeddings": 0,
            "embedding_info": {}
        }
        
        # Analyser la structure
        if isinstance(data, dict):
            stats["structure"] = "dict"
            
            # Chercher 'features' ou 'pairs'
            if "features" in data:
                features = data["features"]
                stats["total_entries"] = len(features)
                logger.info(f"  Structure: dict avec 'features' ({len(features)} entrées)")
                
                # Analyser quelques entrées
                if len(features) > 0:
                    sample = features[0]
                    stats["sample_keys"] = list(sample.keys())
                    
                    # Vérifier si contient embeddings
                    if "embeddings_a" in sample or "embeddings_b" in sample:
                        stats["has_embeddings"] = True
                        logger.info(f"  [OK] Contient des embeddings!")
                        
                        # Compter les entrées avec embeddings
                        for feat in features[:100]:  # Échantillon de 100
                            if "embeddings_a" in feat and "embeddings_b" in feat:
                                if feat["embeddings_a"] and feat["embeddings_b"]:
                                    stats["entries_with_embeddings"] += 1
                        
                        # Estimer le total
                        if stats["entries_with_embeddings"] > 0:
                            ratio = stats["entries_with_embeddings"] / min(100, len(features))
                            stats["estimated_with_embeddings"] = int(len(features) * ratio)
                        
                        # Analyser les embeddings
                        if stats["entries_with_embeddings"] > 0:
                            sample_emb_a = sample.get("embeddings_a", [])
                            if sample_emb_a and len(sample_emb_a) > 0:
                                stats["embedding_info"] = {
                                    "dim": len(sample_emb_a[0]) if isinstance(sample_emb_a[0], list) else "unknown",
                                    "num_images_a": len(sample_emb_a),
                                    "num_images_b": len(sample.get("embeddings_b", [])),
                                    "format": "list_of_lists"
                                }
                                logger.info(f"  Embeddings: {len(sample_emb_a)} images, dim={stats['embedding_info']['dim']}")
            
            elif "pairs" in data:
                pairs = data["pairs"]
                stats["total_entries"] = len(pairs)
                logger.info(f"  Structure: dict avec 'pairs' ({len(pairs)} entrées)")
                
                # Vérifier si les pairs contiennent des embeddings
                if len(pairs) > 0:
                    sample = pairs[0]
                    # Les embeddings sont généralement dans les features, pas directement dans les pairs
                    logger.info(f"  [INFO] Structure 'pairs' - embeddings probablement dans features séparées")
        
        elif isinstance(data, list):
            stats["structure"] = "list"
            stats["total_entries"] = len(data)
            logger.info(f"  Structure: list ({len(data)} entrées)")
            
            if len(data) > 0:
                sample = data[0]
                stats["sample_keys"] = list(sample.keys()) if isinstance(sample, dict) else None
                
                # Vérifier si contient embeddings
                if isinstance(sample, dict) and ("embeddings_a" in sample or "embeddings_b" in sample):
                    stats["has_embeddings"] = True
                    logger.info(f"  [OK] Contient des embeddings!")
        
        return stats
        
    except Exception as e:
        logger.error(f"  [ERROR] Erreur lors de l'analyse: {e}")
        return {
            "file_path": file_path,
            "error": str(e)
        }


def find_embeddings_files(directory: str = ".", pattern: str = "*features*.json") -> List[str]:
    """
    Trouve tous les fichiers JSON de features dans un répertoire
    
    Args:
        directory: Répertoire à chercher
        pattern: Pattern de recherche
    
    Returns:
        Liste des chemins de fichiers
    """
    directory_path = Path(directory)
    files = list(directory_path.glob(pattern))
    
    # Trier par taille (décroissant)
    files_with_size = [(f, f.stat().st_size) for f in files if f.is_file()]
    files_with_size.sort(key=lambda x: x[1], reverse=True)
    
    return [str(f[0]) for f in files_with_size]


def main():
    """Fonction principale"""
    parser = argparse.ArgumentParser(
        description="Identifier le fichier JSON contenant les embeddings CLIP"
    )
    
    parser.add_argument(
        "--file",
        type=str,
        help="Fichier spécifique à analyser"
    )
    
    parser.add_argument(
        "--search",
        action="store_true",
        help="Chercher automatiquement les fichiers features*.json"
    )
    
    parser.add_argument(
        "--directory",
        type=str,
        default=".",
        help="Répertoire pour la recherche (default: .)"
    )
    
    args = parser.parse_args()
    
    logger.info("=" * 60)
    logger.info("Identification des fichiers avec embeddings CLIP")
    logger.info("=" * 60)
    
    files_to_analyze = []
    
    if args.file:
        # Analyser un fichier spécifique
        if not Path(args.file).exists():
            logger.error(f"[ERROR] Fichier non trouvé: {args.file}")
            return
        files_to_analyze = [args.file]
    
    elif args.search:
        # Chercher automatiquement
        logger.info(f"\nRecherche de fichiers features*.json dans: {args.directory}")
        files_to_analyze = find_embeddings_files(args.directory, "*features*.json")
        logger.info(f"  Trouvé {len(files_to_analyze)} fichiers")
    
    else:
        # Par défaut, chercher les fichiers les plus probables
        logger.info("\nRecherche automatique des fichiers features...")
        files_to_analyze = find_embeddings_files(args.directory, "*features*.json")
        
        # Limiter aux 5 plus gros fichiers
        files_to_analyze = files_to_analyze[:5]
        logger.info(f"  Analyse des {len(files_to_analyze)} plus gros fichiers")
    
    if not files_to_analyze:
        logger.warning("[WARN] Aucun fichier trouvé")
        return
    
    # Analyser chaque fichier
    results = []
    for file_path in files_to_analyze:
        stats = analyze_file(file_path)
        results.append(stats)
    
    # Résumé
    logger.info("\n" + "=" * 60)
    logger.info("RESUME")
    logger.info("=" * 60)
    
    files_with_embeddings = [r for r in results if r.get("has_embeddings", False)]
    
    if files_with_embeddings:
        logger.info(f"\n[OK] {len(files_with_embeddings)} fichier(s) avec embeddings trouvé(s):")
        for stats in files_with_embeddings:
            logger.info(f"\n  Fichier: {stats['file_path']}")
            logger.info(f"  Taille: {stats['file_size_mb']:.2f} MB")
            logger.info(f"  Entrées: {stats['total_entries']}")
            if 'estimated_with_embeddings' in stats:
                logger.info(f"  Avec embeddings: ~{stats['estimated_with_embeddings']}")
            if 'embedding_info' in stats and stats['embedding_info']:
                info = stats['embedding_info']
                logger.info(f"  Dimension: {info.get('dim', 'unknown')}")
                logger.info(f"  Images par listing: {info.get('num_images_a', 'unknown')}")
        
        # Recommander le meilleur fichier
        if len(files_with_embeddings) > 0:
            best_file = max(files_with_embeddings, key=lambda x: x.get("total_entries", 0))
            logger.info(f"\n[RECOMMANDATION] Fichier recommandé pour migration:")
            logger.info(f"  {best_file['file_path']}")
            logger.info(f"  ({best_file['total_entries']} entrées, {best_file['file_size_mb']:.2f} MB)")
    else:
        logger.warning("\n[WARN] Aucun fichier avec embeddings trouvé")


if __name__ == "__main__":
    main()

