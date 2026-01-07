# -*- coding: utf-8 -*-
"""
Classes pour la fusion de données
"""
import json
import os
from typing import List, Dict, Set, Tuple, Optional
import pandas as pd

from .base import StepProcessor, DataLoader, DataSaver
from .config import ProjectConfig


class DataMerger(StepProcessor):
    """Fusionne les nouvelles données avec les données existantes"""
    
    def __init__(self, config: Optional[ProjectConfig] = None):
        super().__init__(config, step_name="DataMerging")
    
    def merge_features(
        self,
        existing_file: str,
        new_file: str,
        output_file: Optional[str] = None,
        create_backup: bool = True
    ) -> Dict:
        """
        Fusionne les nouvelles features CLIP avec les existantes
        
        Args:
            existing_file: Fichier JSON avec les features existantes
            new_file: Fichier JSON avec les nouvelles features
            output_file: Fichier de sortie (si None, remplace existing_file)
            create_backup: Créer un backup du fichier existant
        
        Returns:
            Dict avec les statistiques de fusion
        """
        self.logger.info(f"Merging features: {new_file} -> {existing_file}")
        
        # Charger les features existantes
        if not os.path.exists(existing_file):
            raise FileNotFoundError(f"Existing file not found: {existing_file}")
        
        with open(existing_file, 'r', encoding='utf-8') as f:
            existing_data = json.load(f)
        
        existing_features = existing_data.get('features', []) if isinstance(existing_data, dict) else existing_data
        existing_pairs = self._extract_pairs_set(existing_features)
        
        self.logger.info(f"Existing features: {len(existing_features)} pairs")
        
        # Charger les nouvelles features
        if not os.path.exists(new_file):
            raise FileNotFoundError(f"New file not found: {new_file}")
        
        with open(new_file, 'r', encoding='utf-8') as f:
            new_data = json.load(f)
        
        new_features = new_data.get('features', []) if isinstance(new_data, dict) else new_data
        self.logger.info(f"New features: {len(new_features)} pairs")
        
        # Filtrer les nouvelles paires (éviter les doublons)
        new_features_filtered = []
        added_count = 0
        duplicate_count = 0
        
        for feat in new_features:
            pair_id_norm = self._normalize_pair_from_feature(feat)
            
            if pair_id_norm and pair_id_norm not in existing_pairs:
                # Vérifier que les embeddings existent
                emb_a = feat.get('embeddings_a', [])
                emb_b = feat.get('embeddings_b', [])
                if emb_a and emb_b and len(emb_a) > 0 and len(emb_b) > 0:
                    new_features_filtered.append(feat)
                    existing_pairs.add(pair_id_norm)
                    added_count += 1
                else:
                    duplicate_count += 1
            else:
                duplicate_count += 1
        
        self.logger.info(f"New pairs to add: {added_count}")
        if duplicate_count > 0:
            self.logger.info(f"Duplicate pairs (ignored): {duplicate_count}")
        
        if len(new_features_filtered) == 0:
            self.logger.info("No new pairs to add!")
            return {
                'existing_count': len(existing_features),
                'new_count': len(new_features),
                'added_count': 0,
                'duplicate_count': duplicate_count,
                'final_count': len(existing_features)
            }
        
        # Créer backup si demandé
        if create_backup:
            backup_file = existing_file.replace('.json', '_backup.json')
            with open(backup_file, 'w', encoding='utf-8') as f:
                json.dump(existing_data, f, indent=2, ensure_ascii=False)
            self.logger.info(f"Backup created: {backup_file}")
        
        # Fusionner
        merged_features = existing_features + new_features_filtered
        
        # Mettre à jour les métadonnées
        merged_data = {
            'features': merged_features,
            'metadata': existing_data.get('metadata', {}) if isinstance(existing_data, dict) else {}
        }
        
        if 'metadata' in merged_data:
            merged_data['metadata']['total_pairs'] = len(merged_features)
            merged_data['metadata']['last_updated'] = pd.Timestamp.now().isoformat()
        
        # Sauvegarder
        output_file = output_file or existing_file
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(merged_data, f, indent=2, ensure_ascii=False)
        
        self.logger.info(f"Merged features saved to {output_file}")
        
        return {
            'existing_count': len(existing_features),
            'new_count': len(new_features),
            'added_count': added_count,
            'duplicate_count': duplicate_count,
            'final_count': len(merged_features)
        }
    
    def _extract_pairs_set(self, features: List[Dict]) -> Set[Tuple[str, str]]:
        """Extrait l'ensemble des paires normalisées depuis les features"""
        pairs = set()
        for feat in features:
            pair_id_norm = self._normalize_pair_from_feature(feat)
            if pair_id_norm:
                pairs.add(pair_id_norm)
        return pairs
    
    def _normalize_pair_from_feature(self, feat: Dict) -> Optional[Tuple[str, str]]:
        """Normalise une paire depuis un feature dict"""
        pair_id = feat.get('pair_id', '')
        listing_a_id = feat.get('listing_a_id', '')
        listing_b_id = feat.get('listing_b_id', '')
        
        if listing_a_id and listing_b_id:
            id_a = str(listing_a_id).strip()
            id_b = str(listing_b_id).strip()
            return (id_b, id_a) if id_a > id_b else (id_a, id_b)
        elif pair_id and '_' in pair_id:
            parts = pair_id.split('_', 1)
            if len(parts) >= 2:
                id_a = str(parts[0]).strip()
                id_b = str(parts[1]).strip()
                return (id_b, id_a) if id_a > id_b else (id_a, id_b)
        
        return None
    
    def process(self, existing_file: str, new_file: str, output_file: Optional[str] = None, create_backup: bool = True) -> Dict:
        """Process principal"""
        return self.merge_features(existing_file, new_file, output_file, create_backup)


class DatasetMerger(StepProcessor):
    """Fusionne les datasets JSON"""
    
    def __init__(self, config: Optional[ProjectConfig] = None):
        super().__init__(config, step_name="DatasetMerging")
    
    def merge_datasets(
        self,
        existing_file: str,
        new_file: str,
        output_file: Optional[str] = None,
        create_backup: bool = True
    ) -> Dict:
        """Fusionne deux datasets JSON"""
        self.logger.info(f"Merging datasets: {new_file} -> {existing_file}")
        
        # Charger les datasets
        with open(existing_file, 'r', encoding='utf-8') as f:
            existing_data = json.load(f)
        
        with open(new_file, 'r', encoding='utf-8') as f:
            new_data = json.load(f)
        
        existing_pairs = existing_data.get('pairs', [])
        new_pairs = new_data.get('pairs', [])
        
        # Extraire les IDs de paires existantes
        existing_pair_ids = set()
        for pair in existing_pairs:
            listing_a_id = pair.get('listing_a', {}).get('listing_id') if isinstance(pair.get('listing_a'), dict) else None
            listing_b_id = pair.get('listing_b', {}).get('listing_id') if isinstance(pair.get('listing_b'), dict) else None
            if listing_a_id and listing_b_id:
                id_a, id_b = str(listing_a_id).strip(), str(listing_b_id).strip()
                pair_id = (id_b, id_a) if id_a > id_b else (id_a, id_b)
                existing_pair_ids.add(pair_id)
        
        # Filtrer les nouvelles paires
        new_pairs_filtered = []
        added_count = 0
        
        for pair in new_pairs:
            listing_a_id = pair.get('listing_a', {}).get('listing_id') if isinstance(pair.get('listing_a'), dict) else None
            listing_b_id = pair.get('listing_b', {}).get('listing_id') if isinstance(pair.get('listing_b'), dict) else None
            if listing_a_id and listing_b_id:
                id_a, id_b = str(listing_a_id).strip(), str(listing_b_id).strip()
                pair_id = (id_b, id_a) if id_a > id_b else (id_a, id_b)
                
                if pair_id not in existing_pair_ids:
                    new_pairs_filtered.append(pair)
                    existing_pair_ids.add(pair_id)
                    added_count += 1
        
        self.logger.info(f"New pairs to add: {added_count}")
        
        # Fusionner
        merged_pairs = existing_pairs + new_pairs_filtered
        
        # Créer backup
        if create_backup:
            backup_file = existing_file.replace('.json', '_backup.json')
            with open(backup_file, 'w', encoding='utf-8') as f:
                json.dump(existing_data, f, indent=2, ensure_ascii=False)
            self.logger.info(f"Backup created: {backup_file}")
        
        # Sauvegarder
        merged_data = {
            'pairs': merged_pairs,
            'metadata': existing_data.get('metadata', {})
        }
        
        if 'metadata' in merged_data:
            merged_data['metadata']['total_pairs'] = len(merged_pairs)
            merged_data['metadata']['last_updated'] = pd.Timestamp.now().isoformat()
        
        output_file = output_file or existing_file
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(merged_data, f, indent=2, ensure_ascii=False)
        
        self.logger.info(f"Merged dataset saved to {output_file}")
        
        return {
            'existing_count': len(existing_pairs),
            'new_count': len(new_pairs),
            'added_count': added_count,
            'final_count': len(merged_pairs)
        }
    
    def process(self, existing_file: str, new_file: str, output_file: Optional[str] = None, create_backup: bool = True) -> Dict:
        """Process principal"""
        return self.merge_datasets(existing_file, new_file, output_file, create_backup)

