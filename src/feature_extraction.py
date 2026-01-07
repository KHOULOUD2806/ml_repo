# -*- coding: utf-8 -*-
"""
Classes pour l'extraction de features CLIP individuelles
"""
import os
import json
import numpy as np
from typing import List, Dict, Optional, Tuple
from PIL import Image
from io import BytesIO
import torch
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading
import time

from .base import StepProcessor, DataSaver
from .config import ProjectConfig
from .data_preparation import ImageLoader
from models import Dataset

# Configuration des threads (avant imports)
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
os.environ['NUMEXPR_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'

try:
    import clip
    CLIP_AVAILABLE = True
except ImportError:
    CLIP_AVAILABLE = False

try:
    import boto3
    HAS_BOTO3 = True
except ImportError:
    HAS_BOTO3 = False

try:
    import requests
    HAS_REQUESTS = True
except ImportError:
    HAS_REQUESTS = False


class CLIPExtractor(StepProcessor):
    """Extrait les embeddings CLIP individuels pour chaque image"""
    
    def __init__(self, config: Optional[ProjectConfig] = None):
        super().__init__(config, step_name="CLIPExtraction")
        self.image_loader = ImageLoader(config)
        self.clip_model = None
        self.preprocess = None
        self.device = None
        self._embeddings_cache = {}
        self._cache_lock = threading.Lock()
        self._cache_modified = False
        self._load_clip_model()
        self._load_cache()
    
    def _load_clip_model(self):
        """Charge le modèle CLIP"""
        if not CLIP_AVAILABLE:
            raise ImportError("CLIP package not available. Install with: pip install git+https://github.com/openai/CLIP.git")
        
        self.logger.info("Loading CLIP model...")
        self.device = self.config.clip.device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.clip_model, self.preprocess = clip.load(self.config.clip.model_name, device=self.device)
        self.clip_model.eval()
        self.logger.info(f"CLIP model loaded on {self.device}")
    
    def _load_cache(self):
        """Charge le cache des embeddings"""
        cache_file = self.config.paths.embeddings_cache
        if os.path.exists(cache_file):
            try:
                with open(cache_file, 'r', encoding='utf-8') as f:
                    self._embeddings_cache = json.load(f)
                self.logger.info(f"Loaded {len(self._embeddings_cache)} embeddings from cache")
            except Exception as e:
                self.logger.warning(f"Error loading cache: {e}")
                self._embeddings_cache = {}
        else:
            self._embeddings_cache = {}
    
    def _save_cache(self):
        """Sauvegarde le cache des embeddings"""
        if not self._cache_modified:
            return
        
        cache_file = self.config.paths.embeddings_cache
        cache_copy = None
        
        with self._cache_lock:
            if self._embeddings_cache:
                try:
                    import copy
                    cache_copy = copy.deepcopy(self._embeddings_cache)
                    self._cache_modified = False
                except Exception as e:
                    self.logger.warning(f"Error copying cache: {e}")
                    return
        
        if cache_copy is not None:
            try:
                with open(cache_file, 'w', encoding='utf-8') as f:
                    json.dump(cache_copy, f, indent=2)
            except Exception as e:
                self.logger.warning(f"Error saving cache: {e}")
                with self._cache_lock:
                    self._cache_modified = True
    
    def _download_image(self, s3_uri: str) -> Optional[Image.Image]:
        """Télécharge une image depuis S3"""
        try:
            if s3_uri.startswith('s3://'):
                parts = s3_uri.replace('s3://', '').split('/', 1)
                bucket = parts[0]
                key = parts[1] if len(parts) > 1 else ''
            else:
                bucket = self.config.s3.bucket
                key = s3_uri
            
            if HAS_BOTO3:
                s3_client = boto3.client(
                    's3',
                    endpoint_url=self.config.s3.endpoint_url,
                    aws_access_key_id=self.config.s3.access_key_id,
                    aws_secret_access_key=self.config.s3.secret_access_key
                )
                response = s3_client.get_object(Bucket=bucket, Key=key)
                return Image.open(BytesIO(response['Body'].read()))
            elif HAS_REQUESTS:
                url = f"{self.config.s3.endpoint_url.rstrip('/')}/{bucket}/{key}"
                auth = (self.config.s3.access_key_id, self.config.s3.secret_access_key) if self.config.s3.access_key_id else None
                response = requests.get(url, auth=auth, timeout=10, stream=True)
                if response.status_code == 200:
                    return Image.open(BytesIO(response.content))
        except Exception as e:
            self.logger.debug(f"Error downloading image {s3_uri}: {e}")
            return None
        return None
    
    def _extract_embeddings_batch(self, images: List[Image.Image]) -> np.ndarray:
        """Extrait les embeddings CLIP pour un batch d'images"""
        if not images:
            return np.array([])
        
        try:
            image_tensors = torch.stack([self.preprocess(img) for img in images]).to(self.device)
            with torch.no_grad():
                embeddings = self.clip_model.encode_image(image_tensors)
                # Normaliser les embeddings
                embeddings = embeddings / embeddings.norm(dim=-1, keepdim=True)
            return embeddings.cpu().numpy()
        except Exception as e:
            self.logger.warning(f"Error extracting embeddings: {e}")
            return np.array([])
    
    def extract_embeddings_for_listing(
        self,
        listing_id: str,
        image_uris: List[str],
        use_cache: bool = True
    ) -> Optional[np.ndarray]:
        """
        Extrait les embeddings CLIP individuels pour un listing
        
        Args:
            listing_id: ID du listing
            image_uris: Liste des URIs S3 des images
            use_cache: Utiliser le cache si disponible
        
        Returns:
            Array numpy de shape (N, 512) où N est le nombre d'images (max MAX_IMAGES_PER_LISTING)
        """
        # Vérifier le cache
        if use_cache and listing_id in self._embeddings_cache:
            cached = self._embeddings_cache[listing_id]
            if isinstance(cached, list) and len(cached) > 0:
                return np.array(cached)
        
        # Limiter le nombre d'images
        max_images = min(len(image_uris), self.config.clip.max_images_per_listing)
        image_uris = image_uris[:max_images]
        
        # Télécharger les images
        images = []
        for img_uri in image_uris:
            img = self._download_image(img_uri)
            if img:
                images.append(img)
        
        if not images:
            return None
        
        # Extraire les embeddings par batch
        all_embeddings = []
        batch_size = self.config.clip.batch_size
        
        for i in range(0, len(images), batch_size):
            batch = images[i:i+batch_size]
            batch_embeddings = self._extract_embeddings_batch(batch)
            if batch_embeddings.size > 0:
                all_embeddings.append(batch_embeddings)
        
        if not all_embeddings:
            return None
        
        # Concaténer tous les embeddings
        embeddings = np.concatenate(all_embeddings, axis=0)
        
        # Mettre en cache
        with self._cache_lock:
            self._embeddings_cache[listing_id] = embeddings.tolist()
            self._cache_modified = True
        
        return embeddings
    
    def extract_embeddings_for_dataset(
        self,
        dataset: Dataset,
        max_workers: int = 1,
        save_periodically: bool = True
    ) -> Dict[str, np.ndarray]:
        """
        Extrait les embeddings pour tous les listings d'un dataset
        
        Args:
            dataset: Dataset contenant les paires
            max_workers: Nombre de workers pour le traitement parallèle (1 = séquentiel)
            save_periodically: Sauvegarder le cache périodiquement
        
        Returns:
            Dict mapping listing_id -> embeddings array (N, 512)
        """
        self.logger.info(f"Extracting embeddings for dataset with {len(dataset.pairs)} pairs")
        
        # Collecter les listings uniques
        unique_listings = {}
        for pair in dataset.pairs:
            listing_a_id = pair.listing_a.listing_id
            listing_b_id = pair.listing_b.listing_id
            
            if listing_a_id not in unique_listings:
                unique_listings[listing_a_id] = pair.listing_a.images or []
            if listing_b_id not in unique_listings:
                unique_listings[listing_b_id] = pair.listing_b.images or []
        
        self.logger.info(f"Found {len(unique_listings)} unique listings")
        
        # Séparer les listings déjà en cache
        listings_to_process = []
        embeddings_dict = {}
        cached_count = 0
        
        for listing_id, images in unique_listings.items():
            if listing_id in self._embeddings_cache:
                cached = self._embeddings_cache[listing_id]
                if isinstance(cached, list) and len(cached) > 0:
                    embeddings_dict[listing_id] = np.array(cached)
                    cached_count += 1
                else:
                    listings_to_process.append((listing_id, images))
            else:
                listings_to_process.append((listing_id, images))
        
        self.logger.info(f"{cached_count} embeddings from cache, {len(listings_to_process)} to process")
        
        # Traiter les listings
        processed = 0
        failed = 0
        start_time = time.time()
        last_save_time = start_time
        
        if max_workers == 1:
            # Mode séquentiel
            self.logger.info("Processing sequentially (no threads)")
            for listing_id, images in listings_to_process:
                try:
                    emb = self.extract_embeddings_for_listing(listing_id, images)
                    if emb is not None:
                        embeddings_dict[listing_id] = emb
                        processed += 1
                        
                        if processed % 10 == 0:
                            elapsed = time.time() - start_time
                            rate = processed / elapsed if elapsed > 0 else 0
                            remaining = (len(listings_to_process) - processed) / rate if rate > 0 else 0
                            self.logger.info(f"Progress: {processed}/{len(listings_to_process)} ({rate:.2f} listings/s, ~{remaining/60:.1f}min remaining)")
                        
                        # Sauvegarder périodiquement
                        if save_periodically and (processed % 50 == 0 or (time.time() - last_save_time) >= 30):
                            self._save_cache()
                            last_save_time = time.time()
                    else:
                        failed += 1
                except Exception as e:
                    failed += 1
                    if failed <= 10:
                        self.logger.warning(f"Failed for {listing_id[:20]}...: {str(e)[:80]}")
        else:
            # Mode parallèle
            self.logger.info(f"Processing in parallel with {max_workers} workers")
            try:
                with ThreadPoolExecutor(max_workers=max_workers) as executor:
                    futures = {
                        executor.submit(self.extract_embeddings_for_listing, listing_id, images): listing_id
                        for listing_id, images in listings_to_process
                    }
                    
                    for future in as_completed(futures):
                        listing_id = futures[future]
                        try:
                            emb = future.result(timeout=120)
                            if emb is not None:
                                embeddings_dict[listing_id] = emb
                                processed += 1
                                
                                if processed % 20 == 0:
                                    elapsed = time.time() - start_time
                                    rate = processed / elapsed if elapsed > 0 else 0
                                    self.logger.info(f"Progress: {processed}/{len(listings_to_process)} ({rate:.1f} listings/s)")
                                
                                # Sauvegarder périodiquement
                                if save_periodically and (processed % 50 == 0 or (time.time() - last_save_time) >= 30):
                                    self._save_cache()
                                    last_save_time = time.time()
                            else:
                                failed += 1
                        except Exception as e:
                            failed += 1
                            if failed <= 10:
                                self.logger.warning(f"Failed for {listing_id[:20]}...: {str(e)[:80]}")
            except RuntimeError as e:
                if "can't start new thread" in str(e).lower():
                    self.logger.warning("Thread error, falling back to sequential mode")
                    # Traiter les restants séquentiellement
                    remaining = [(lid, imgs) for lid, imgs in listings_to_process if lid not in embeddings_dict]
                    for listing_id, images in remaining:
                        try:
                            emb = self.extract_embeddings_for_listing(listing_id, images)
                            if emb is not None:
                                embeddings_dict[listing_id] = emb
                                processed += 1
                        except Exception:
                            failed += 1
        
        # Sauvegarde finale
        self._save_cache()
        
        total_elapsed = time.time() - start_time
        rate = processed / total_elapsed if total_elapsed > 0 else 0
        self.logger.info(f"Extraction completed: {processed} listings in {total_elapsed:.1f}s ({rate:.1f} listings/s)")
        if failed > 0:
            self.logger.warning(f"{failed} listings failed")
        
        return embeddings_dict
    
    def process(self, dataset: Dataset, max_workers: int = 1, save_periodically: bool = True) -> Dict[str, np.ndarray]:
        """Process principal"""
        return self.extract_embeddings_for_dataset(dataset, max_workers, save_periodically)


class CLIPFeatureBuilder(StepProcessor):
    """Construit les features CLIP pour les paires"""
    
    def __init__(self, config: Optional[ProjectConfig] = None):
        super().__init__(config, step_name="CLIPFeatureBuilding")
        self.clip_extractor = CLIPExtractor(config)
    
    def build_features_for_dataset(
        self,
        dataset: Dataset,
        embeddings_dict: Optional[Dict[str, np.ndarray]] = None,
        max_workers: int = 1
    ) -> List[Dict]:
        """
        Construit les features CLIP pour toutes les paires du dataset
        
        Args:
            dataset: Dataset contenant les paires
            embeddings_dict: Dict des embeddings (si None, les extrait)
            max_workers: Nombre de workers pour l'extraction
        
        Returns:
            Liste de dicts avec les features pour chaque paire
        """
        self.logger.info(f"Building CLIP features for {len(dataset.pairs)} pairs")
        
        # Extraire les embeddings si non fournis
        if embeddings_dict is None:
            self.logger.info("Extracting embeddings...")
            embeddings_dict = self.clip_extractor.extract_embeddings_for_dataset(dataset, max_workers)
        
        # Construire les features pour chaque paire
        features = []
        
        for pair in dataset.pairs:
            listing_a_id = pair.listing_a.listing_id
            listing_b_id = pair.listing_b.listing_id
            
            emb_a = embeddings_dict.get(listing_a_id)
            emb_b = embeddings_dict.get(listing_b_id)
            
            # Calculer la similarité moyenne (pour compatibilité)
            similarity = 0.0
            if emb_a is not None and emb_b is not None and len(emb_a) > 0 and len(emb_b) > 0:
                avg_emb_a = np.mean(emb_a, axis=0)
                avg_emb_b = np.mean(emb_b, axis=0)
                similarity = float(np.dot(avg_emb_a, avg_emb_b))
            
            feature_dict = {
                'pair_id': f"{listing_a_id}_{listing_b_id}",
                'listing_a_id': listing_a_id,
                'listing_b_id': listing_b_id,
                'label': pair.label.value if pair.label else None,
                'label_numeric': pair.label_numeric,
                'image_similarity': similarity
            }
            
            # Ajouter les embeddings individuels (pas moyennés)
            if emb_a is not None:
                feature_dict['embeddings_a'] = emb_a.tolist()  # List of N embeddings (each 512D)
                feature_dict['num_images_a'] = len(emb_a)
            else:
                feature_dict['embeddings_a'] = []
                feature_dict['num_images_a'] = 0
            
            if emb_b is not None:
                feature_dict['embeddings_b'] = emb_b.tolist()  # List of N embeddings (each 512D)
                feature_dict['num_images_b'] = len(emb_b)
            else:
                feature_dict['embeddings_b'] = []
                feature_dict['num_images_b'] = 0
            
            features.append(feature_dict)
        
        self.logger.info(f"Built features for {len(features)} pairs")
        return features
    
    def process(self, dataset: Dataset, embeddings_dict: Optional[Dict[str, np.ndarray]] = None, max_workers: int = 1) -> List[Dict]:
        """Process principal"""
        return self.build_features_for_dataset(dataset, embeddings_dict, max_workers)


class CLIPFeatureSaver(DataSaver):
    """Sauvegarde les features CLIP"""
    
    def __init__(self, config: Optional[ProjectConfig] = None):
        super().__init__(config, step_name="CLIPFeatureSaving")
    
    def save_features(
        self,
        features: List[Dict],
        output_file: str,
        metadata: Optional[Dict] = None
    ) -> bool:
        """Sauvegarde les features vers un fichier JSON"""
        self.logger.info(f"Saving {len(features)} features to {output_file}")
        
        output_data = {
            'features': features,
            'metadata': metadata or {}
        }
        
        # Mettre à jour les métadonnées
        if 'metadata' in output_data:
            output_data['metadata'].update({
                'total_pairs': len(features),
                'clip_model': 'ViT-B/32',
                'embedding_dim': 512,
                'max_images_per_listing': 30,
                'format': '2xNx512 (2 listings, N images per listing, 512D per embedding)'
            })
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(output_data, f, indent=2, ensure_ascii=False)
        
        self.logger.info(f"Features saved to {output_file}")
        return True
    
    def _save_data(self, data: Any, destination: str, **kwargs) -> bool:
        """Implémentation de la sauvegarde"""
        if isinstance(data, list):
            metadata = kwargs.get('metadata')
            return self.save_features(data, destination, metadata)
        return False

