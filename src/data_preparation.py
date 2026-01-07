# -*- coding: utf-8 -*-
"""
Classes pour la préparation des données
"""
import os
import json
import pandas as pd
from typing import List, Dict, Optional, Set, Tuple
from collections import defaultdict
import boto3
from qdrant_client import QdrantClient
import re

from .base import StepProcessor, DataLoader, DataSaver
from .config import ProjectConfig
from models import Listing, ListingPair, Dataset, ClassificationLabel


class MetadataExtractor(StepProcessor):
    """Extrait les métadonnées depuis les fichiers JSON"""
    
    def __init__(self, config: Optional[ProjectConfig] = None):
        super().__init__(config, step_name="MetadataExtraction")
        self._json_path_index = {}
        self._metadata_cache = {}
        self._build_json_index()
    
    def _build_json_index(self):
        """Construit l'index des fichiers JSON"""
        self.logger.info("Building JSON file index...")
        
        base_paths = [
            self.config.paths.real_estate_records_dir,
            os.path.join(os.getcwd(), self.config.paths.real_estate_records_dir),
        ]
        
        sources = ['immowelt', 'kleinanzeigen']
        formats = ['scraped_data_structured_2', 'scraped_data_json_2']
        
        for base_path in base_paths:
            if not os.path.exists(base_path):
                continue
            
            for fmt in formats:
                for src in sources:
                    json_dir = os.path.join(base_path, fmt, src)
                    if os.path.exists(json_dir):
                        for filename in os.listdir(json_dir):
                            if filename.endswith('.json'):
                                listing_id = filename[:-5]
                                key = (listing_id, src, fmt)
                                full_path = os.path.abspath(os.path.join(json_dir, filename))
                                if os.path.exists(full_path):
                                    self._json_path_index[key] = full_path
        
        self.logger.info(f"Indexed {len(self._json_path_index)} JSON files")
    
    def extract_metadata(self, listing_id: str, source: Optional[str] = None) -> Dict:
        """Extrait les métadonnées pour un listing"""
        cache_key = (listing_id, source)
        if cache_key in self._metadata_cache:
            return self._metadata_cache[cache_key]
        
        # Chercher dans l'index
        sources_to_try = [source] if source else ['immowelt', 'kleinanzeigen']
        json_path = None
        
        for src in sources_to_try:
            # Essayer structured format d'abord
            key = (listing_id, src, 'scraped_data_structured_2')
            if key in self._json_path_index:
                json_path = self._json_path_index[key]
                if os.path.exists(json_path):
                    break
        
        if not json_path:
            for src in sources_to_try:
                key = (listing_id, src, 'scraped_data_json_2')
                if key in self._json_path_index:
                    json_path = self._json_path_index[key]
                    if os.path.exists(json_path):
                        break
        
        if json_path and os.path.exists(json_path):
            metadata = self._load_metadata_from_json(json_path, listing_id, source)
            self._metadata_cache[cache_key] = metadata
            return metadata
        
        # Fallback: Qdrant
        return self._load_metadata_from_qdrant(listing_id)
    
    def _load_metadata_from_json(self, json_path: str, listing_id: str, source: Optional[str]) -> Dict:
        """Charge les métadonnées depuis un fichier JSON"""
        try:
            with open(json_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            metadata = {'listing_id': listing_id}
            
            # Détecter le format
            is_structured = 'scraped_data_structured' in json_path
            
            if is_structured:
                # Format structuré
                metadata['price'] = self._extract_price_structured(data)
                metadata['sqm'] = self._extract_sqm_structured(data)
                metadata['rooms'] = self._extract_rooms_structured(data)
                metadata['floor'] = self._extract_floor_structured(data)
            else:
                # Format original
                metadata['price'] = self._extract_price_original(data)
                metadata['sqm'] = self._extract_sqm_original(data)
                metadata['rooms'] = self._extract_rooms_original(data)
                metadata['floor'] = self._extract_floor_original(data)
            
            # Adresse (commun aux deux formats)
            address_struct = data.get('address_struct', {})
            metadata['postal_code'] = address_struct.get('postal_code')
            metadata['city'] = address_struct.get('city')
            metadata['street'] = address_struct.get('street')
            
            # Source
            if source:
                metadata['source'] = source
            elif '/immowelt/' in json_path:
                metadata['source'] = 'immowelt'
            elif '/kleinanzeigen/' in json_path:
                metadata['source'] = 'kleinanzeigen'
            else:
                metadata['source'] = 'unknown'
            
            # URL
            metadata['url'] = data.get('card_url') or data.get('url')
            
            return metadata
        except Exception as e:
            self.logger.warning(f"Error loading JSON {json_path}: {e}")
            return {}
    
    def _extract_price_structured(self, data: Dict) -> Optional[float]:
        """Extrait le prix depuis le format structuré"""
        try:
            price_str = data.get('pricing_sale', {}).get('asking_price', {}).get('amount')
            if not price_str:
                price_str = data.get('pricing_rental', {}).get('monthly_rent', {}).get('amount')
            return float(price_str) if price_str else None
        except:
            return None
    
    def _extract_sqm_structured(self, data: Dict) -> Optional[float]:
        """Extrait le sqm depuis le format structuré"""
        try:
            sqm_str = data.get('areas', {}).get('living_area_m2')
            if not sqm_str:
                sqm_str = data.get('areas', {}).get('area_floor_m2')
            return float(sqm_str) if sqm_str else None
        except:
            return None
    
    def _extract_rooms_structured(self, data: Dict) -> Optional[int]:
        """Extrait le nombre de pièces depuis le format structuré"""
        try:
            rooms = data.get('rooms_layout', {}).get('number_of_rooms')
            return int(rooms) if rooms else None
        except:
            return None
    
    def _extract_floor_structured(self, data: Dict) -> Optional[int]:
        """Extrait l'étage depuis le format structuré"""
        try:
            floor = (data.get('building_structure', {}).get('floor_number') or
                    data.get('building_structure', {}).get('floor') or
                    data.get('floor_number') or
                    data.get('floor'))
            return int(floor) if floor is not None else None
        except:
            return None
    
    def _extract_price_original(self, data: Dict) -> Optional[float]:
        """Extrait le prix depuis le format original"""
        try:
            price_str = data.get('pricing_rental', {}).get('monthly_rent', {}).get('amount')
            if not price_str:
                price_str = data.get('price')
            return float(price_str) if price_str else None
        except:
            return None
    
    def _extract_sqm_original(self, data: Dict) -> Optional[float]:
        """Extrait le sqm depuis le format original"""
        try:
            sqm_str = data.get('areas', {}).get('area_floor_m2')
            if not sqm_str:
                sqm_str = data.get('living_area_m2') or data.get('sqm')
            return float(sqm_str) if sqm_str else None
        except:
            return None
    
    def _extract_rooms_original(self, data: Dict) -> Optional[int]:
        """Extrait le nombre de pièces depuis le format original"""
        try:
            rooms = (data.get('rooms_layout', {}).get('number_of_rooms') or
                    data.get('number_of_rooms') or
                    data.get('rooms'))
            return int(rooms) if rooms else None
        except:
            return None
    
    def _extract_floor_original(self, data: Dict) -> Optional[int]:
        """Extrait l'étage depuis le format original"""
        try:
            floor = (data.get('building_structure', {}).get('floor_number') or
                    data.get('building_structure', {}).get('floor') or
                    data.get('floor_number') or
                    data.get('floor'))
            return int(floor) if floor is not None else None
        except:
            return None
    
    def _load_metadata_from_qdrant(self, listing_id: str) -> Dict:
        """Charge les métadonnées depuis Qdrant (fallback)"""
        try:
            qdrant_client = QdrantClient(
                url=self.config.qdrant.url,
                api_key=self.config.qdrant.api_key,
                check_compatibility=False
            )
            
            scroll_result, _ = qdrant_client.scroll(
                collection_name=self.config.qdrant.collection_name,
                scroll_filter={"must": [{"key": "listing_id", "match": {"value": listing_id}}]},
                limit=1,
                with_payload=True
            )
            
            if not scroll_result:
                return {}
            
            payload = scroll_result[0].payload
            metadata = {}
            
            if payload.get('price'):
                metadata['price'] = float(payload.get('price'))
            if payload.get('sqm'):
                metadata['sqm'] = float(payload.get('sqm'))
            if payload.get('number_of_rooms'):
                metadata['rooms'] = int(payload.get('number_of_rooms'))
            
            return metadata
        except Exception as e:
            self.logger.warning(f"Error loading from Qdrant: {e}")
            return {}
    
    def process(self, listing_id: str, source: Optional[str] = None) -> Dict:
        """Process principal"""
        return self.extract_metadata(listing_id, source)


class ImageLoader(StepProcessor):
    """Charge les images depuis S3"""
    
    def __init__(self, config: Optional[ProjectConfig] = None):
        super().__init__(config, step_name="ImageLoading")
        self.s3_client = boto3.client(
            's3',
            endpoint_url=self.config.s3.endpoint_url,
            aws_access_key_id=self.config.s3.access_key_id,
            aws_secret_access_key=self.config.s3.secret_access_key
        )
        self._images_cache = {}
    
    def load_images(self, listing_id: str, source: Optional[str] = None) -> List[str]:
        """Charge les images pour un listing"""
        cache_key = (listing_id, source)
        if cache_key in self._images_cache:
            return self._images_cache[cache_key]
        
        # Méthode 1: Via Qdrant pour obtenir le prefix S3
        images = self._load_images_via_qdrant(listing_id)
        if images:
            self._images_cache[cache_key] = images
            return images
        
        # Méthode 2: Recherche directe S3
        images = self._load_images_direct_s3(listing_id, source)
        if images:
            self._images_cache[cache_key] = images
            return images
        
        self._images_cache[cache_key] = []
        return []
    
    def _load_images_via_qdrant(self, listing_id: str) -> List[str]:
        """Charge les images via Qdrant"""
        try:
            qdrant_client = QdrantClient(
                url=self.config.qdrant.url,
                api_key=self.config.qdrant.api_key,
                check_compatibility=False
            )
            
            scroll_result, _ = qdrant_client.scroll(
                collection_name=self.config.qdrant.collection_name,
                scroll_filter={"must": [{"key": "listing_id", "match": {"value": listing_id}}]},
                limit=1,
                with_payload=True
            )
            
            if not scroll_result:
                return []
            
            s3_uri = scroll_result[0].payload.get('s3_uri')
            if not s3_uri:
                return []
            
            # Extraire le prefix
            match = re.match(
                r's3://[^/]+/(data/bronze/listings_images/files/source/[^/]+/region/[^/]+/local_date/[^/]+)',
                s3_uri
            )
            if not match:
                return []
            
            prefix = f"{match.group(1)}/"
            file_prefix = f"{prefix}{listing_id}__"
            
            # Lister les images
            image_keys = []
            paginator = self.s3_client.get_paginator('list_objects_v2')
            for page in paginator.paginate(Bucket=self.config.s3.bucket, Prefix=file_prefix):
                for obj in page.get('Contents', []):
                    key = obj.get('Key', '')
                    if key and key.lower().endswith(('.jpg', '.jpeg', '.png', '.gif', '.bmp', '.webp')):
                        image_keys.append(key)
            
            return [f"s3://{self.config.s3.bucket}/{key}" for key in image_keys]
        except Exception as e:
            self.logger.warning(f"Error loading images via Qdrant: {e}")
            return []
    
    def _load_images_direct_s3(self, listing_id: str, source: Optional[str] = None) -> List[str]:
        """Charge les images directement depuis S3"""
        sources_to_try = [source] if source and source in ['immowelt', 'kleinanzeigen'] else ['immowelt', 'kleinanzeigen']
        regions = ['Berlin', 'berlin']
        
        for try_source in sources_to_try:
            for region in regions:
                base_prefix = f"data/bronze/listings_images/files/source/{try_source}/region/{region}/local_date/"
                
                try:
                    paginator = self.s3_client.get_paginator('list_objects_v2')
                    date_folders = set()
                    
                    # Obtenir les dossiers de dates (limiter à 10)
                    date_count = 0
                    for page in paginator.paginate(Bucket=self.config.s3.bucket, Prefix=base_prefix, Delimiter='/'):
                        for prefix_info in page.get('CommonPrefixes', []):
                            prefix = prefix_info.get('Prefix', '')
                            if prefix:
                                date_folders.add(prefix)
                                date_count += 1
                                if date_count >= 10:
                                    break
                        if date_count >= 10:
                            break
                    
                    # Chercher dans les 5 dossiers les plus récents
                    for date_prefix in sorted(date_folders, reverse=True)[:5]:
                        file_prefix = f"{date_prefix}{listing_id}__"
                        
                        image_keys = []
                        for page in paginator.paginate(Bucket=self.config.s3.bucket, Prefix=file_prefix, MaxKeys=20):
                            for obj in page.get('Contents', []):
                                key = obj.get('Key', '')
                                if key and key.lower().endswith(('.jpg', '.jpeg', '.png', '.gif', '.bmp', '.webp')):
                                    image_keys.append(f"s3://{self.config.s3.bucket}/{key}")
                        
                        if image_keys:
                            return image_keys
                except Exception:
                    continue
        
        return []
    
    def process(self, listing_id: str, source: Optional[str] = None) -> List[str]:
        """Process principal"""
        return self.load_images(listing_id, source)


class DatasetBuilder(StepProcessor):
    """Construit un Dataset depuis un CSV"""
    
    def __init__(self, config: Optional[ProjectConfig] = None):
        super().__init__(config, step_name="DatasetBuilding")
        self.metadata_extractor = MetadataExtractor(config)
        self.image_loader = ImageLoader(config)
    
    def build_from_csv(self, csv_path: str, check_images: bool = True) -> Dataset:
        """Construit un Dataset depuis un CSV"""
        self.logger.info(f"Loading CSV: {csv_path}")
        
        # Détecter le délimiteur
        delimiter = self._detect_delimiter(csv_path)
        
        # Charger le CSV
        df = pd.read_csv(csv_path, delimiter=delimiter, encoding='utf-8-sig')
        self.logger.info(f"Loaded {len(df)} pairs from CSV")
        
        # Vérifier les colonnes requises
        if 'listing_id_a' not in df.columns or 'listing_id_b' not in df.columns:
            raise ValueError("CSV must contain 'listing_id_a' and 'listing_id_b' columns")
        
        pairs = []
        for idx, row in df.iterrows():
            try:
                listing_a_id = str(row['listing_id_a']).strip()
                listing_b_id = str(row['listing_id_b']).strip()
                
                # Extraire métadonnées
                meta_a = self.metadata_extractor.extract_metadata(listing_a_id)
                meta_b = self.metadata_extractor.extract_metadata(listing_b_id)
                
                # Charger images
                images_a = []
                images_b = []
                if check_images:
                    images_a = self.image_loader.load_images(listing_a_id, meta_a.get('source'))
                    images_b = self.image_loader.load_images(listing_b_id, meta_b.get('source'))
                
                # Créer les objets Listing
                listing_a = self._create_listing(listing_a_id, meta_a, images_a)
                listing_b = self._create_listing(listing_b_id, meta_b, images_b)
                
                # Extraire les labels
                is_duplicate = None
                is_same_building = None
                if 'is_duplicate' in row and pd.notna(row['is_duplicate']):
                    try:
                        is_duplicate = int(str(row['is_duplicate']).strip())
                    except:
                        pass
                
                if 'is_same_building_but_no_duplicate' in row and pd.notna(row['is_same_building_but_no_duplicate']):
                    try:
                        is_same_building = int(str(row['is_same_building_but_no_duplicate']).strip())
                    except:
                        pass
                
                # Déterminer le label
                label, label_numeric = self._derive_label(is_duplicate, is_same_building)
                
                # Créer la paire
                pair = ListingPair(
                    listing_a=listing_a,
                    listing_b=listing_b,
                    is_duplicate=is_duplicate,
                    is_same_building_but_no_duplicate=is_same_building,
                    label=label,
                    label_numeric=label_numeric
                )
                
                pairs.append(pair)
                
                if (idx + 1) % 100 == 0:
                    self.logger.info(f"Processed {idx + 1}/{len(df)} pairs...")
            
            except Exception as e:
                self.logger.warning(f"Error processing pair {idx}: {e}")
                continue
        
        self.logger.info(f"Built dataset with {len(pairs)} pairs")
        
        return Dataset(
            pairs=pairs,
            metadata={
                "source_csv": csv_path,
                "total_pairs": len(pairs),
                "created_at": pd.Timestamp.now().isoformat()
            }
        )
    
    def _detect_delimiter(self, csv_path: str) -> str:
        """Détecte le délimiteur du CSV"""
        with open(csv_path, 'r', encoding='utf-8-sig') as f:
            first_line = f.readline()
            semicolon_count = first_line.count(';')
            comma_count = first_line.count(',')
            return ';' if semicolon_count > comma_count else ','
    
    def _create_listing(self, listing_id: str, metadata: Dict, images: List[str]) -> Listing:
        """Crée un objet Listing depuis les métadonnées"""
        return Listing(
            listing_id=listing_id,
            source=metadata.get('source', 'unknown'),
            images=images,
            price=metadata.get('price'),
            sqm=metadata.get('sqm'),
            rooms=metadata.get('rooms'),
            floor=metadata.get('floor'),
            postal_code=metadata.get('postal_code'),
            city=metadata.get('city'),
            street=metadata.get('street'),
            address_hash=metadata.get('address_hash'),
            url=metadata.get('url')
        )
    
    def _derive_label(self, is_duplicate: Optional[int], is_same_building: Optional[int]) -> Tuple[Optional[ClassificationLabel], Optional[int]]:
        """Dérive le label depuis is_duplicate et is_same_building"""
        if is_duplicate is not None:
            if is_duplicate == 1:
                return ClassificationLabel.DUPLICATE, 0
            elif is_duplicate == 0:
                if is_same_building == 1:
                    return ClassificationLabel.SAME_HOUSE, 1
                else:
                    return ClassificationLabel.NONE, 2
        
        return None, None
    
    def process(self, csv_path: str, check_images: bool = True) -> Dataset:
        """Process principal"""
        return self.build_from_csv(csv_path, check_images)

