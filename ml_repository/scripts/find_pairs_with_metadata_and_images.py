#!/usr/bin/env python3
"""
Trouver des paires qui ont à la fois métadonnées ET images dans S3
"""
import sys
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from utils.s3_utils import S3Client

def log(msg):
    sys.stderr.write(str(msg) + '\n')
    sys.stderr.flush()

def has_images(listing_id: str, s3_client: S3Client) -> bool:
    """Vérifier si un listing a des images"""
    try:
        sources = ['immowelt', 'kleinanzeigen']
        regions = ['Berlin', 'berlin']
        for source in sources:
            for region in regions:
                base_prefix = f"data/bronze/listings_images/files/source/{source}/region/{region}/local_date/"
                files = s3_client.list_files(base_prefix, max_keys=200)
                date_folders = []
                for file_path in files:
                    if '/local_date/' in file_path:
                        parts = file_path.split('/local_date/')
                        if len(parts) > 1:
                            date_part = parts[1].split('/')[0]
                            if date_part and date_part not in date_folders:
                                date_folders.append(date_part)
                for date_folder in sorted(set(date_folders), reverse=True)[:2]:
                    file_prefix = f"{base_prefix}{date_folder}/{listing_id}__"
                    files = s3_client.list_files(file_prefix, max_keys=5)
                    if any(f.lower().endswith(('.jpg', '.jpeg', '.png')) for f in files):
                        return True
        return False
    except:
        return False

def has_metadata_in_html(listing_id: str, s3_client: S3Client) -> bool:
    """Vérifier si un listing a un fichier HTML (qui contient les métadonnées)"""
    try:
        sources = ['immowelt', 'kleinanzeigen']
        regions = ['Berlin', 'berlin']
        for source in sources:
            for region in regions:
                base_prefix = f"data/bronze/detail_html/files/source/{source}/region/{region}/local_date/"
                files = s3_client.list_files(base_prefix, max_keys=500)
                if any(f'id={listing_id}' in f for f in files):
                    return True
        return False
    except:
        return False

def find_pairs_with_both():
    """Trouver des paires qui ont images ET métadonnées"""
    log("="*60)
    log("Recherche de paires avec images ET metadonnees")
    log("="*60)
    
    s3_client = S3Client()
    
    # Charger toutes les paires de test
    test_file = Path(__file__).parent.parent / "test_data" / "real_labels.jsonl"
    with open(test_file, 'r', encoding='utf-8') as f:
        pairs = [json.loads(l) for l in f if l.strip()]
    
    log(f"\nVerification de {len(pairs)} paire(s)...")
    
    valid_pairs = []
    
    for i, pair in enumerate(pairs, 1):
        id_a = pair.get('id_a')
        id_b = pair.get('id_b')
        
        log(f"\n[{i}] Pair: {id_a[:12]}... vs {id_b[:12]}...")
        
        # Vérifier images
        has_img_a = has_images(id_a, s3_client)
        has_img_b = has_images(id_b, s3_client)
        log(f"  Images A: {'OUI' if has_img_a else 'NON'}")
        log(f"  Images B: {'OUI' if has_img_b else 'NON'}")
        
        # Vérifier métadonnées (HTML)
        has_meta_a = has_metadata_in_html(id_a, s3_client)
        has_meta_b = has_metadata_in_html(id_b, s3_client)
        log(f"  Metadata A: {'OUI' if has_meta_a else 'NON'}")
        log(f"  Metadata B: {'OUI' if has_meta_b else 'NON'}")
        
        # Si les deux ont images ET métadonnées
        if has_img_a and has_img_b and has_meta_a and has_meta_b:
            log(f"  ✓ VALIDE - Les deux ont images et metadonnees!")
            valid_pairs.append(pair)
        elif has_img_a and has_img_b:
            log(f"  ⚠ Partiel - Images OK mais metadonnees manquantes")
        else:
            log(f"  ✗ INCOMPLET")
    
    log(f"\n" + "="*60)
    log(f"RESULTAT: {len(valid_pairs)} paire(s) valide(s)")
    log("="*60)
    
    if valid_pairs:
        # Sauvegarder
        output_file = Path(__file__).parent.parent / "test_data" / "pairs_with_metadata_images.jsonl"
        with open(output_file, 'w', encoding='utf-8') as f:
            for pair in valid_pairs:
                f.write(json.dumps(pair) + '\n')
        
        log(f"\nFichier cree: {output_file}")
        log(f"  Contient {len(valid_pairs)} paire(s) avec images ET metadonnees")
        log(f"\nPour utiliser:")
        log(f"  python scripts/workflow_complete.py --import {output_file}")
    else:
        log("\nAucune paire complete trouvee.")
        log("Les metadonnees sont probablement dans les fichiers HTML")
        log("qui necessitent un parsing pour etre extraites.")

if __name__ == "__main__":
    find_pairs_with_both()






