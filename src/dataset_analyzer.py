# -*- coding: utf-8 -*-
"""
Classes pour analyser les datasets
"""
import json
import os
from typing import Dict, Optional
from collections import Counter
from datetime import datetime

from .base import StepProcessor
from .config import ProjectConfig
from models import Dataset


class DatasetAnalyzer(StepProcessor):
    """Analyse les datasets et calcule les statistiques"""
    
    def __init__(self, config: Optional[ProjectConfig] = None):
        super().__init__(config, step_name="DatasetAnalysis")
    
    def analyze_dataset(self, dataset_file: str) -> Dict:
        """
        Analyse un dataset et retourne les statistiques
        
        Returns:
            Dict avec les statistiques du dataset
        """
        self.logger.info(f"Analyzing dataset: {dataset_file}")
        
        if not os.path.exists(dataset_file):
            raise FileNotFoundError(f"Dataset file not found: {dataset_file}")
        
        # Charger le dataset
        with open(dataset_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        dataset = Dataset(**data)
        
        # Compter par label
        label_counts = Counter()
        label_numeric_counts = Counter()
        is_duplicate_counts = Counter()
        is_same_building_counts = Counter()
        
        total_pairs = len(dataset.pairs)
        
        for pair in dataset.pairs:
            # Par label
            if pair.label:
                label_counts[pair.label.value] += 1
            
            # Par label_numeric
            if pair.label_numeric is not None:
                label_numeric_counts[pair.label_numeric] += 1
            
            # Par is_duplicate
            if pair.is_duplicate is not None:
                is_duplicate_counts[pair.is_duplicate] += 1
            
            # Par is_same_building_but_no_duplicate
            if pair.is_same_building_but_no_duplicate is not None:
                is_same_building_counts[pair.is_same_building_but_no_duplicate] += 1
        
        # Statistiques
        stats = {
            'dataset_file': dataset_file,
            'total_pairs': total_pairs,
            'by_label': {
                'duplicate': label_counts.get('duplicate', 0),
                'same_house': label_counts.get('same_house', 0),
                'none': label_counts.get('none', 0),
                'unlabeled': total_pairs - sum(label_counts.values())
            },
            'by_label_numeric': {
                '0 (duplicate)': label_numeric_counts.get(0, 0),
                '1 (same_house)': label_numeric_counts.get(1, 0),
                '2 (none)': label_numeric_counts.get(2, 0),
                'unlabeled': total_pairs - sum(label_numeric_counts.values())
            },
            'by_is_duplicate': {
                '1 (duplicate)': is_duplicate_counts.get(1, 0),
                '0 (not duplicate)': is_duplicate_counts.get(0, 0),
                'unlabeled': total_pairs - sum(is_duplicate_counts.values())
            },
            'by_is_same_building': {
                '1 (same building)': is_same_building_counts.get(1, 0),
                '0 (not same building)': is_same_building_counts.get(0, 0),
                'unlabeled': total_pairs - sum(is_same_building_counts.values())
            },
            'metadata': dataset.metadata or {}
        }
        
        # Calculer les pourcentages
        if total_pairs > 0:
            stats['percentages'] = {
                'duplicate': (stats['by_label']['duplicate'] / total_pairs) * 100,
                'same_house': (stats['by_label']['same_house'] / total_pairs) * 100,
                'none': (stats['by_label']['none'] / total_pairs) * 100,
                'unlabeled': (stats['by_label']['unlabeled'] / total_pairs) * 100
            }
        
        return stats
    
    def analyze_features_file(self, features_file: str) -> Dict:
        """
        Analyse un fichier de features CLIP et retourne les statistiques
        
        Returns:
            Dict avec les statistiques des features
        """
        self.logger.info(f"Analyzing features file: {features_file}")
        
        if not os.path.exists(features_file):
            raise FileNotFoundError(f"Features file not found: {features_file}")
        
        # Charger les features
        with open(features_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        features = data.get('features', []) if isinstance(data, dict) else data
        
        # Compter par label
        label_counts = Counter()
        label_numeric_counts = Counter()
        
        total_pairs = len(features)
        pairs_with_embeddings = 0
        pairs_without_embeddings = 0
        
        for feat in features:
            label = feat.get('label')
            label_numeric = feat.get('label_numeric')
            
            if label:
                label_counts[label] += 1
            if label_numeric is not None:
                label_numeric_counts[label_numeric] += 1
            
            # Vérifier les embeddings
            emb_a = feat.get('embeddings_a', [])
            emb_b = feat.get('embeddings_b', [])
            
            if emb_a and emb_b and len(emb_a) > 0 and len(emb_b) > 0:
                pairs_with_embeddings += 1
            else:
                pairs_without_embeddings += 1
        
        stats = {
            'features_file': features_file,
            'total_pairs': total_pairs,
            'by_label': {
                'duplicate': label_counts.get('duplicate', 0),
                'same_house': label_counts.get('same_house', 0),
                'none': label_counts.get('none', 0),
                'unlabeled': total_pairs - sum(label_counts.values())
            },
            'by_label_numeric': {
                '0 (duplicate)': label_numeric_counts.get(0, 0),
                '1 (same_house)': label_numeric_counts.get(1, 0),
                '2 (none)': label_numeric_counts.get(2, 0),
                'unlabeled': total_pairs - sum(label_numeric_counts.values())
            },
            'embeddings': {
                'with_embeddings': pairs_with_embeddings,
                'without_embeddings': pairs_without_embeddings
            },
            'metadata': data.get('metadata', {}) if isinstance(data, dict) else {}
        }
        
        # Calculer les pourcentages
        if total_pairs > 0:
            stats['percentages'] = {
                'duplicate': (stats['by_label']['duplicate'] / total_pairs) * 100,
                'same_house': (stats['by_label']['same_house'] / total_pairs) * 100,
                'none': (stats['by_label']['none'] / total_pairs) * 100,
                'unlabeled': (stats['by_label']['unlabeled'] / total_pairs) * 100
            }
        
        return stats
    
    def find_latest_dataset(self, dataset_dir: str = ".") -> Optional[str]:
        """Trouve le dataset le plus récent"""
        dataset_files = []
        
        for filename in os.listdir(dataset_dir):
            if filename.startswith('dataset') and filename.endswith('.json'):
                filepath = os.path.join(dataset_dir, filename)
                mtime = os.path.getmtime(filepath)
                dataset_files.append((mtime, filepath))
        
        if not dataset_files:
            return None
        
        # Trier par date de modification (plus récent en premier)
        dataset_files.sort(reverse=True)
        return dataset_files[0][1]
    
    def find_latest_features(self, features_dir: str = ".") -> Optional[str]:
        """Trouve le fichier de features le plus récent"""
        features_files = []
        
        for filename in os.listdir(features_dir):
            if 'features_clip' in filename and filename.endswith('.json'):
                filepath = os.path.join(features_dir, filename)
                mtime = os.path.getmtime(filepath)
                features_files.append((mtime, filepath))
        
        if not features_files:
            return None
        
        # Trier par date de modification (plus récent en premier)
        features_files.sort(reverse=True)
        return features_files[0][1]
    
    def print_statistics(self, stats: Dict):
        """Affiche les statistiques de manière lisible"""
        print("\n" + "=" * 80)
        print("STATISTIQUES DU DATASET")
        print("=" * 80)
        print(f"\nFichier: {stats.get('dataset_file') or stats.get('features_file', 'N/A')}")
        print(f"Total de paires: {stats['total_pairs']}")
        
        print("\n📊 Distribution par LABEL:")
        print("-" * 80)
        by_label = stats['by_label']
        print(f"  duplicate:     {by_label['duplicate']:6d} ({stats.get('percentages', {}).get('duplicate', 0):5.1f}%)")
        print(f"  same_house:     {by_label['same_house']:6d} ({stats.get('percentages', {}).get('same_house', 0):5.1f}%)")
        print(f"  none:           {by_label['none']:6d} ({stats.get('percentages', {}).get('none', 0):5.1f}%)")
        print(f"  unlabeled:     {by_label['unlabeled']:6d} ({stats.get('percentages', {}).get('unlabeled', 0):5.1f}%)")
        
        if 'by_label_numeric' in stats:
            print("\n📊 Distribution par LABEL_NUMERIC:")
            print("-" * 80)
            by_numeric = stats['by_label_numeric']
            print(f"  0 (duplicate): {by_numeric.get('0 (duplicate)', 0):6d}")
            print(f"  1 (same_house): {by_numeric.get('1 (same_house)', 0):6d}")
            print(f"  2 (none):       {by_numeric.get('2 (none)', 0):6d}")
            print(f"  unlabeled:     {by_numeric.get('unlabeled', 0):6d}")
        
        if 'embeddings' in stats:
            print("\n📊 Embeddings CLIP:")
            print("-" * 80)
            emb = stats['embeddings']
            print(f"  Avec embeddings:    {emb['with_embeddings']:6d}")
            print(f"  Sans embeddings:   {emb['without_embeddings']:6d}")
        
        if 'metadata' in stats and stats['metadata']:
            print("\n📊 Métadonnées:")
            print("-" * 80)
            for key, value in stats['metadata'].items():
                print(f"  {key}: {value}")
        
        print("\n" + "=" * 80)
    
    def process(self, dataset_file: Optional[str] = None, features_file: Optional[str] = None) -> Dict:
        """Process principal - analyse le dataset le plus récent si non spécifié"""
        if dataset_file:
            stats = self.analyze_dataset(dataset_file)
        elif features_file:
            stats = self.analyze_features_file(features_file)
        else:
            # Chercher le dataset le plus récent
            latest_dataset = self.find_latest_dataset()
            latest_features = self.find_latest_features()
            
            if latest_features:
                self.logger.info(f"Found latest features file: {latest_features}")
                stats = self.analyze_features_file(latest_features)
            elif latest_dataset:
                self.logger.info(f"Found latest dataset file: {latest_dataset}")
                stats = self.analyze_dataset(latest_dataset)
            else:
                raise FileNotFoundError("No dataset or features file found")
        
        self.print_statistics(stats)
        return stats


