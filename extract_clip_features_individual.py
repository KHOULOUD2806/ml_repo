#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Extract individual CLIP embeddings for each image (not averaged)
Saves all embeddings per listing for CNN processing
"""

# CRITICAL: Set thread limits BEFORE any imports to prevent OpenBLAS from creating too many threads
import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
os.environ['NUMEXPR_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['GOTO_NUM_THREADS'] = '1'

# Now safe to import other modules
import sys
import json
import numpy as np
from PIL import Image
from io import BytesIO
import torch
from concurrent.futures import ThreadPoolExecutor, as_completed
from collections import defaultdict

# Try to import boto3, fallback to requests if not available
HAS_BOTO3 = False
HAS_REQUESTS = False

try:
    import boto3
    HAS_BOTO3 = True
except ImportError:
    pass

try:
    import requests
    HAS_REQUESTS = True
except ImportError:
    pass

if not HAS_BOTO3 and not HAS_REQUESTS:
    print("⚠️  boto3 et requests non disponibles. Installation requise:")
    print("   pip install boto3")
    print("   ou")
    print("   pip install requests")
    print("")
    print("Le script ne peut pas fonctionner sans l'un de ces packages.")
    sys.exit(1)

try:
    import clip
except ImportError:
    print("❌ Package 'clip' non installé")
    print("   Installe avec: pip install git+https://github.com/openai/CLIP.git")
    sys.exit(1)

# Add paths for imports
script_dir = os.path.dirname(os.path.abspath(__file__))
possible_paths = [script_dir, '/workspace', os.getcwd()]
for path in possible_paths:
    if path and os.path.exists(path) and path not in sys.path:
        sys.path.insert(0, path)

from models import Dataset

# S3 Configuration (import from extract_clip_features or define here)
try:
    from extract_clip_features import (
        ENDPOINT_URL, ACCESS_KEY_ID, SECRET_ACCESS_KEY, S3_BUCKET,
        extract_clip_embeddings_batch, compute_image_similarity
    )
    # Try to import download function, but we'll redefine it if needed
    try:
        from extract_clip_features import download_image_from_s3 as _download_func
    except ImportError:
        _download_func = None
except ImportError:
    # Define S3 config here if extract_clip_features not available
    ENDPOINT_URL = os.getenv('ENDPOINT_URL', 'https://p3i6.fra.idrivee2-26.com')
    ACCESS_KEY_ID = os.getenv('ACCESS_KEY_ID', '8WnCTirsh2NuPPqf9U0c')
    SECRET_ACCESS_KEY = os.getenv('SECRET_ACCESS_KEY', 'zF798XMXcQouOJI51EQadAXO9FeOrKjNC0iqGu1x')
    S3_BUCKET = "vone-staging"
    _download_func = None

# Define download function that works with or without boto3
def download_image_from_s3(s3_client_or_none, s3_uri):
    """Download image from S3 - works with boto3 or requests"""
    try:
        # Parse S3 URI
        if s3_uri.startswith('s3://'):
            parts = s3_uri.replace('s3://', '').split('/', 1)
            bucket = parts[0]
            key = parts[1] if len(parts) > 1 else ''
        else:
            bucket = S3_BUCKET
            key = s3_uri
        
        if HAS_BOTO3 and s3_client_or_none is not None:
            # Use boto3 (original method)
            response = s3_client_or_none.get_object(Bucket=bucket, Key=key)
            return Image.open(BytesIO(response['Body'].read()))
        elif HAS_REQUESTS:
            # Use requests as fallback (HTTP request to S3 endpoint)
            # Build URL: endpoint_url/bucket/key
            url = f"{ENDPOINT_URL.rstrip('/')}/{bucket}/{key}"
            
            # For S3-compatible storage, we might need to sign the request
            # For now, try simple auth (works with some S3-compatible services)
            auth = (ACCESS_KEY_ID, SECRET_ACCESS_KEY) if ACCESS_KEY_ID and SECRET_ACCESS_KEY else None
            
            response = requests.get(url, auth=auth, timeout=10, stream=True)
            if response.status_code == 200:
                return Image.open(BytesIO(response.content))
            else:
                # Try without auth (public bucket)
                response = requests.get(url, timeout=10, stream=True)
                if response.status_code == 200:
                    return Image.open(BytesIO(response.content))
                return None
        else:
            return None
    except Exception as e:
        return None

# Import extract_clip_embeddings_batch and compute_image_similarity if available
try:
    from extract_clip_features import extract_clip_embeddings_batch, compute_image_similarity
except ImportError:
    # Define basic versions if extract_clip_features not available
    def extract_clip_embeddings_batch(images, model, preprocess, device):
        """Extract CLIP embeddings for a batch of images"""
        if not images:
            return []
        try:
            image_tensors = torch.stack([preprocess(img) for img in images]).to(device)
            with torch.no_grad():
                embeddings = model.encode_image(image_tensors)
                embeddings = embeddings / embeddings.norm(dim=-1, keepdim=True)
            return embeddings.cpu().numpy()
        except Exception:
            return []
    
    def compute_image_similarity(emb_a, emb_b):
        """Compute cosine similarity between two embeddings"""
        return np.dot(emb_a, emb_b)

# Maximum number of images per listing to keep
MAX_IMAGES_PER_LISTING = int(os.getenv('MAX_IMAGES_PER_LISTING', '30'))

# Cache file for individual CLIP embeddings
INDIVIDUAL_EMBEDDINGS_CACHE_FILE = "clip_embeddings_individual_cache.json"

# Global cache for individual embeddings
_individual_embeddings_cache = None
_individual_cache_modified = False
_individual_cache_lock = None

def init_individual_cache_lock():
    """Initialize cache lock for thread-safe access"""
    global _individual_cache_lock
    if _individual_cache_lock is None:
        import threading
        _individual_cache_lock = threading.Lock()
    return _individual_cache_lock

def load_individual_embeddings_cache():
    """Load individual embeddings cache from file (thread-safe)"""
    global _individual_embeddings_cache
    if _individual_embeddings_cache is None:
        lock = init_individual_cache_lock()
        with lock:
            if _individual_embeddings_cache is None:  # Double-check
                if os.path.exists(INDIVIDUAL_EMBEDDINGS_CACHE_FILE):
                    try:
                        with open(INDIVIDUAL_EMBEDDINGS_CACHE_FILE, 'r', encoding='utf-8') as f:
                            _individual_embeddings_cache = json.load(f)
                        print(f"[INFO] Cache chargé: {len(_individual_embeddings_cache)} embeddings individuels")
                    except Exception as e:
                        print(f"[WARNING] Erreur chargement cache: {e}")
                        _individual_embeddings_cache = {}
                else:
                    _individual_embeddings_cache = {}
    return _individual_embeddings_cache

def save_individual_embeddings_cache():
    """Save individual embeddings cache to file (thread-safe)"""
    global _individual_embeddings_cache, _individual_cache_modified
    lock = init_individual_cache_lock()
    cache_copy = None
    should_save = False
    
    with lock:
        if _individual_embeddings_cache is not None and _individual_cache_modified:
            import copy
            try:
                cache_copy = copy.deepcopy(_individual_embeddings_cache)
                _individual_cache_modified = False
                should_save = True
            except Exception as e:
                return
    
    if should_save and cache_copy is not None:
        try:
            with open(INDIVIDUAL_EMBEDDINGS_CACHE_FILE, 'w', encoding='utf-8') as f:
                json.dump(cache_copy, f, indent=2)
        except Exception as e:
            with lock:
                _individual_cache_modified = True

def get_cached_individual_embedding(listing_id):
    """Get cached individual embeddings for a listing (thread-safe)"""
    cache = load_individual_embeddings_cache()
    lock = init_individual_cache_lock()
    with lock:
        cached = cache.get(listing_id)
        if cached:
            return np.array(cached)
    return None

def cache_individual_embedding(listing_id, embeddings):
    """Cache individual embeddings for a listing (thread-safe)"""
    global _individual_embeddings_cache, _individual_cache_modified
    cache = load_individual_embeddings_cache()
    lock = init_individual_cache_lock()
    with lock:
        cache[listing_id] = embeddings.tolist() if isinstance(embeddings, np.ndarray) else embeddings
        _individual_embeddings_cache = cache
        _individual_cache_modified = True

def process_listing_images_individual(listing_id, listing_images, s3_client_or_none, clip_model, preprocess, device):
    """Extract individual CLIP embeddings for all images of a listing"""
    
    if not listing_images:
        return None
    
    # Download images - use sequential if S3_WORKERS is 1, otherwise parallel
    images = []
    s3_workers = int(os.getenv('S3_WORKERS', '1'))  # Default to 1 (sequential) to avoid thread errors
    max_images = min(len(listing_images), MAX_IMAGES_PER_LISTING)
    
    if s3_workers == 1:
        # Sequential download (no threads)
        for img_uri in listing_images[:max_images]:
            try:
                image = download_image_from_s3(s3_client_or_none, img_uri)
                if image:
                    images.append(image)
            except Exception:
                # Skip failed downloads
                pass
    else:
        # Parallel download with threads
        try:
            with ThreadPoolExecutor(max_workers=s3_workers) as executor:
                futures = {executor.submit(download_image_from_s3, s3_client_or_none, img_uri): img_uri 
                          for img_uri in listing_images[:max_images]}
                
                for future in as_completed(futures):
                    try:
                        image = future.result(timeout=10)  # 10s timeout per image
                        if image:
                            images.append(image)
                    except Exception:
                        # Skip failed downloads
                        pass
        except RuntimeError as e:
            # If thread creation fails, fallback to sequential
            if "can't start new thread" in str(e).lower():
                for img_uri in listing_images[:max_images]:
                    try:
                        image = download_image_from_s3(s3_client_or_none, img_uri)
                        if image:
                            images.append(image)
                    except Exception:
                        pass
    
    if not images:
        return None
    
    # Process in batches
    batch_size = int(os.getenv('CLIP_BATCH_SIZE', '64'))  # Increased back to 64 for speed
    all_embeddings = []
    
    for i in range(0, len(images), batch_size):
        batch = images[i:i+batch_size]
        batch_embeddings = extract_clip_embeddings_batch(batch, clip_model, preprocess, device)
        all_embeddings.extend(batch_embeddings)
    
    if not all_embeddings:
        return None
    
    # Return all individual embeddings (not averaged)
    # Shape: (N, 512) where N is number of images (up to MAX_IMAGES_PER_LISTING)
    return np.array(all_embeddings)

def main():
    # Configure UTF-8 encoding for Windows console
    if sys.platform == 'win32':
        try:
            sys.stdout.reconfigure(encoding='utf-8')
            sys.stderr.reconfigure(encoding='utf-8')
        except AttributeError:
            # Python < 3.7
            pass
    
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset_file", nargs="?", default="dataset_full_labeled.json", help="Dataset JSON file")
    parser.add_argument("output_file", nargs="?", default="features_clip_individual.json", help="Output features file")
    args = parser.parse_args()

    dataset_file = args.dataset_file
    output_file = args.output_file

    if not os.path.exists(dataset_file):
        print(f"❌ Dataset file not found: {dataset_file}")
        sys.exit(1)

    print("=" * 80)
    print("EXTRACTION DES FEATURES CLIP INDIVIDUELLES (2xNx512)")
    print("=" * 80)
    print(f"📊 Input: {dataset_file}")
    print(f"📝 Output: {output_file}")
    print(f"📊 Max images per listing: {MAX_IMAGES_PER_LISTING}")
    print()

    # Load dataset
    print("[INFO] Chargement du dataset...")
    with open(dataset_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    dataset = Dataset(**data)
    print(f"[OK] {len(dataset.pairs)} paires chargées")
    print()

    # Load CLIP model
    print("[INFO] Chargement du modèle CLIP...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, preprocess = clip.load("ViT-B/32", device=device)
    model.eval()
    print(f"[OK] Modèle CLIP chargé sur {device}")
    print()

    # S3 client (or None if boto3 not available)
    if HAS_BOTO3:
        try:
            s3_client = boto3.client(
                's3',
                endpoint_url=ENDPOINT_URL,
                aws_access_key_id=ACCESS_KEY_ID,
                aws_secret_access_key=SECRET_ACCESS_KEY
            )
            print("[OK] Client S3 boto3 initialisé")
        except Exception as e:
            print(f"[WARNING] Erreur initialisation boto3: {e}")
            s3_client = None
    else:
        s3_client = None
        print("[INFO] boto3 non disponible, utilisation de requests pour téléchargements S3")

    # Collect unique listings
    print("[INFO] Collecte des listings uniques...")
    
    # Try to load listings_cache.json first (faster!)
    listings_cache_file = 'listings_cache.json'
    listings_cache = {}
    if os.path.exists(listings_cache_file):
        print(f"[INFO] Chargement du cache listings ({listings_cache_file})...")
        try:
            with open(listings_cache_file, 'r', encoding='utf-8') as f:
                listings_cache = json.load(f)
            print(f"✅ {len(listings_cache)} listings dans le cache")
        except Exception as e:
            print(f"⚠️  Erreur chargement cache: {e}")
    
    unique_listings = {}
    for pair in dataset.pairs:
        listing_a_id = pair.listing_a.listing_id
        listing_b_id = pair.listing_b.listing_id
        
        # Use cache if available, otherwise use dataset
        if listing_a_id not in unique_listings:
            if listing_a_id in listings_cache:
                cached_data = listings_cache[listing_a_id]
                unique_listings[listing_a_id] = cached_data.get('images', []) or []
            else:
                unique_listings[listing_a_id] = pair.listing_a.images or []
        
        if listing_b_id not in unique_listings:
            if listing_b_id in listings_cache:
                cached_data = listings_cache[listing_b_id]
                unique_listings[listing_b_id] = cached_data.get('images', []) or []
            else:
                unique_listings[listing_b_id] = pair.listing_b.images or []
    
    from_cache = sum(1 for lid in unique_listings.keys() if lid in listings_cache)
    print(f"[OK] {len(unique_listings)} listings uniques")
    print(f"   {from_cache} depuis cache, {len(unique_listings) - from_cache} depuis dataset")
    print()

    # Extract embeddings for all unique listings (in parallel, with cache support)
    print("[INFO] Extraction des embeddings CLIP individuels...")
    embeddings_dict = {}
    
    # Load cache first
    load_individual_embeddings_cache()
    
    total = len(unique_listings)
    # Default to 1 worker (sequential) to avoid thread exhaustion errors
    max_workers = int(os.getenv('CLIP_WORKERS', '1'))  # Default to 1 (sequential mode)
    use_sequential = os.getenv('FORCE_SEQUENTIAL', 'false').lower() == 'true' or max_workers == 1
    processed = 0
    failed = 0
    cached_count = 0
    
    # Separate cached and uncached listings
    listings_to_process = []
    for listing_id, images in unique_listings.items():
        cached_emb = get_cached_individual_embedding(listing_id)
        if cached_emb is not None:
            embeddings_dict[listing_id] = cached_emb.tolist()
            cached_count += 1
        else:
            listings_to_process.append((listing_id, images))
    
    print(f"[OK] {cached_count} embeddings depuis cache")
    print(f"[INFO] {len(listings_to_process)} listings à traiter...")
    if use_sequential:
        print("[INFO] Mode séquentiel (1 listing à la fois, pas de threads)")
    else:
        print(f"[INFO] Mode parallèle avec {max_workers} workers")
    print()
    
    if listings_to_process:
        # Use batch processing only if we have many listings (to avoid thread exhaustion)
        # For smaller datasets, process all at once for maximum speed
        use_batch_processing = len(listings_to_process) > 200
        BATCH_SIZE = 100 if use_batch_processing else len(listings_to_process)
        
        if use_batch_processing:
            num_batches = (len(listings_to_process) + BATCH_SIZE - 1) // BATCH_SIZE
            print(f"[INFO] Traitement par batches de {BATCH_SIZE} listings ({num_batches} batches)...")
        else:
            print(f"[INFO] Traitement de tous les listings en parallèle (mode rapide)...")
        print()
        
        import time
        start_time = time.time()
        last_save_time = start_time
        
        for batch_idx in range(0, len(listings_to_process), BATCH_SIZE):
            batch_listings = listings_to_process[batch_idx:batch_idx + BATCH_SIZE]
            batch_num = (batch_idx // BATCH_SIZE) + 1 if use_batch_processing else 1
            total_batches = (len(listings_to_process) + BATCH_SIZE - 1) // BATCH_SIZE if use_batch_processing else 1
            
            if use_batch_processing:
                print(f"[BATCH {batch_num}/{total_batches}] Traitement de {len(batch_listings)} listings...")
            
            batch_start_time = time.time()
            
            # Use sequential processing if forced or if max_workers == 1
            if use_sequential:
                # Sequential processing (no threads)
                for listing_id, images in batch_listings:
                    try:
                        emb = process_listing_images_individual(listing_id, images, s3_client, model, preprocess, device)
                        if emb is not None:
                            embeddings_dict[listing_id] = emb.tolist()
                            cache_individual_embedding(listing_id, emb)
                            processed += 1
                            
                            # Log progress
                            if processed % 10 == 0 or processed == len(listings_to_process):
                                elapsed = time.time() - start_time
                                rate = processed / elapsed if elapsed > 0 else 0
                                remaining = (len(listings_to_process) - processed) / rate if rate > 0 else 0
                                print(f"  ⏳ Progress: {processed}/{len(listings_to_process)} traités ({rate:.2f} listings/s, ~{remaining/60:.1f}min restantes)")
                            
                            # Save cache periodically
                            current_time = time.time()
                            if processed % 50 == 0 or (current_time - last_save_time) >= 30:
                                save_individual_embeddings_cache()
                                last_save_time = current_time
                    except Exception as e:
                        failed += 1
                        error_msg = str(e)[:80]
                        if failed <= 10:
                            print(f"  [ERROR] Failed for {listing_id[:20]}...: {error_msg}")
                        elif failed == 11:
                            print(f"  [WARNING] Plus de 10 erreurs, arrêt des logs d'erreur...")
            else:
                # Parallel processing with automatic fallback to sequential
                try:
                    with ThreadPoolExecutor(max_workers=max_workers) as executor:
                        futures = {executor.submit(process_listing_images_individual, listing_id, images, s3_client, model, preprocess, device): listing_id 
                                  for listing_id, images in batch_listings}
                        
                        for future in as_completed(futures):
                            listing_id = futures[future]
                            try:
                                emb = future.result(timeout=120)  # 2 minutes max per listing
                                if emb is not None:
                                    embeddings_dict[listing_id] = emb.tolist()
                                    cache_individual_embedding(listing_id, emb)
                                    processed += 1
                                    
                                    # Log progress
                                    if processed % 20 == 0 or processed == len(listings_to_process):
                                        elapsed = time.time() - start_time
                                        rate = processed / elapsed if elapsed > 0 else 0
                                        print(f"  ⏳ Progress: {processed}/{len(listings_to_process)} traités ({rate:.1f} listings/s)")
                                    
                                    # Save cache periodically
                                    current_time = time.time()
                                    if processed % 50 == 0 or (current_time - last_save_time) >= 30:
                                        save_individual_embeddings_cache()
                                        last_save_time = current_time
                            except Exception as e:
                                failed += 1
                                error_msg = str(e)[:80]
                                # Check if it's a thread error
                                if "can't start new thread" in str(e).lower() or "resource temporarily unavailable" in str(e).lower():
                                    print(f"  ⚠️  Erreur de threads détectée, basculement en mode séquentiel pour les listings restants...")
                                    # Cancel remaining futures and process sequentially
                                    for f in futures:
                                        f.cancel()
                                    # Process remaining listings in this batch sequentially
                                    remaining_in_batch = [(lid, imgs) for lid, imgs in batch_listings if lid not in embeddings_dict]
                                    for listing_id, images in remaining_in_batch:
                                        try:
                                            emb = process_listing_images_individual(listing_id, images, s3_client, model, preprocess, device)
                                            if emb is not None:
                                                embeddings_dict[listing_id] = emb.tolist()
                                                cache_individual_embedding(listing_id, emb)
                                                processed += 1
                                                
                                                if processed % 10 == 0:
                                                    elapsed = time.time() - start_time
                                                    rate = processed / elapsed if elapsed > 0 else 0
                                                    print(f"  ⏳ Progress: {processed}/{len(listings_to_process)} traités ({rate:.2f} listings/s)")
                                                
                                                current_time = time.time()
                                                if processed % 50 == 0 or (current_time - last_save_time) >= 30:
                                                    save_individual_embeddings_cache()
                                                    last_save_time = current_time
                                        except Exception as e2:
                                            failed += 1
                                    break
                                else:
                                    if failed <= 10:
                                        print(f"  [ERROR] Failed for {listing_id[:20]}...: {error_msg}")
                                    elif failed == 11:
                                        print(f"  [WARNING] Plus de 10 erreurs, arrêt des logs d'erreur...")
                except RuntimeError as e:
                    if "can't start new thread" in str(e).lower():
                        print(f"  ⚠️  Impossible de créer des threads, basculement en mode séquentiel...")
                        # Process all in this batch sequentially
                        for listing_id, images in batch_listings:
                            if listing_id not in embeddings_dict:
                                try:
                                    emb = process_listing_images_individual(listing_id, images, s3_client, model, preprocess, device)
                                    if emb is not None:
                                        embeddings_dict[listing_id] = emb.tolist()
                                        cache_individual_embedding(listing_id, emb)
                                        processed += 1
                                        
                                        if processed % 10 == 0:
                                            elapsed = time.time() - start_time
                                            rate = processed / elapsed if elapsed > 0 else 0
                                            print(f"  ⏳ Progress: {processed}/{len(listings_to_process)} traités ({rate:.2f} listings/s)")
                                        
                                        current_time = time.time()
                                        if processed % 50 == 0 or (current_time - last_save_time) >= 30:
                                            save_individual_embeddings_cache()
                                            last_save_time = current_time
                                except Exception as e2:
                                    failed += 1
            
            if use_batch_processing:
                batch_elapsed = time.time() - batch_start_time
                print(f"  ✅ Batch terminé: {processed}/{len(listings_to_process)} traités ({batch_elapsed:.1f}s)")
                print()
        
        # Final cache save
        save_individual_embeddings_cache()
        
        total_elapsed = time.time() - start_time
        rate = processed / total_elapsed if total_elapsed > 0 else 0
        print(f"[OK] Traitement terminé: {processed} listings en {total_elapsed:.1f}s ({rate:.1f} listings/s)")
        print()

    print(f"[OK] {len(embeddings_dict)} embeddings extraits")
    print()

    # Extract features for pairs
    print("[INFO] Création des features pour les paires...")
    features = []
    
    for pair in dataset.pairs:
        listing_a_id = pair.listing_a.listing_id
        listing_b_id = pair.listing_b.listing_id
        
        emb_a_list = embeddings_dict.get(listing_a_id)  # List of embeddings (N x 512)
        emb_b_list = embeddings_dict.get(listing_b_id)  # List of embeddings (N x 512)
        
        # Compute similarity from average embeddings
        if emb_a_list and emb_b_list:
            avg_emb_a = np.mean(emb_a_list, axis=0)
            avg_emb_b = np.mean(emb_b_list, axis=0)
            similarity = compute_image_similarity(avg_emb_a, avg_emb_b)
        else:
            similarity = 0.0
        
        feature_dict = {
            'pair_id': f"{listing_a_id}_{listing_b_id}",
            'listing_a_id': listing_a_id,
            'listing_b_id': listing_b_id,
            'label': pair.label.value if pair.label else None,
            'label_numeric': pair.label_numeric,
            'image_similarity': float(similarity)
        }
        
        # Add individual embeddings (not averaged)
        if emb_a_list:
            feature_dict['embeddings_a'] = emb_a_list  # List of N embeddings (each 512D)
            feature_dict['num_images_a'] = len(emb_a_list)
        if emb_b_list:
            feature_dict['embeddings_b'] = emb_b_list  # List of N embeddings (each 512D)
            feature_dict['num_images_b'] = len(emb_b_list)
        
        features.append(feature_dict)

    # Save features
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump({
            'features': features,
            'metadata': {
                'total_pairs': len(features),
                'clip_model': 'ViT-B/32',
                'embedding_dim': 512,
                'max_images_per_listing': MAX_IMAGES_PER_LISTING,
                'format': '2xNx512 (2 listings, N images per listing, 512D per embedding)'
            }
        }, f, indent=2)

    print(f"✅ Features sauvegardées: {output_file}")
    print(f"📊 {len(features)} paires avec embeddings CLIP individuels")
    print(f"📊 Format: 2xNx512 (2 listings, N images per listing, 512D per embedding)")
    print(f"📊 Max images per listing: {MAX_IMAGES_PER_LISTING}")
    print()
    print("💡 Prochaine étape: python step3b_create_ordered_pairs.py pour ordonner les embeddings")

if __name__ == "__main__":
    main()
