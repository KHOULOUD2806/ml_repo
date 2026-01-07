# -*- coding: utf-8 -*-
"""
Pipeline orchestrateur principal
"""
from typing import Dict, Optional, List
from enum import Enum

from .base import StepProcessor
from .config import ProjectConfig
from .data_preparation import DatasetBuilder
from .candidate_generation import CandidateGenerator, CandidateCSVExporter
from .feature_extraction import CLIPExtractor, CLIPFeatureBuilder, CLIPFeatureSaver
from .data_merging import DataMerger, DatasetMerger
from .training import ModelTrainer
from models import Dataset


class PipelineStep(Enum):
    """Étapes du pipeline"""
    BUILD_DATASET = "build_dataset"
    GENERATE_CANDIDATES = "generate_candidates"
    EXTRACT_FEATURES = "extract_features"
    MERGE_DATA = "merge_data"
    TRAIN_MODEL = "train_model"


class Pipeline(StepProcessor):
    """Pipeline orchestrateur pour toutes les étapes du projet"""
    
    def __init__(self, config: Optional[ProjectConfig] = None):
        super().__init__(config, step_name="Pipeline")
        
        # Initialiser les processeurs
        self.dataset_builder = DatasetBuilder(config)
        self.candidate_generator = CandidateGenerator(config)
        self.candidate_exporter = CandidateCSVExporter(config)
        self.clip_extractor = CLIPExtractor(config)
        self.feature_builder = CLIPFeatureBuilder(config)
        self.feature_saver = CLIPFeatureSaver(config)
        self.data_merger = DataMerger(config)
        self.dataset_merger = DatasetMerger(config)
        self.model_trainer = ModelTrainer(config)
    
    def build_dataset_from_csv(
        self,
        csv_path: str,
        output_file: Optional[str] = None,
        check_images: bool = True
    ) -> Dataset:
        """Étape 1: Construire un dataset depuis un CSV"""
        self.logger.info(f"[STEP 1] Building dataset from CSV: {csv_path}")
        
        dataset = self.dataset_builder.build_from_csv(csv_path, check_images)
        
        if output_file:
            self._save_dataset(dataset, output_file)
        
        return dataset
    
    def generate_candidates(
        self,
        all_listings: Dict,
        existing_pairs: set,
        output_file: str,
        max_candidates: int = 500,
        strategy: str = "enhanced"
    ) -> List:
        """Étape 2: Générer des candidats same_house"""
        self.logger.info(f"[STEP 2] Generating candidates (strategy: {strategy}, max: {max_candidates})")
        
        candidates = self.candidate_generator.generate_candidates(
            all_listings, existing_pairs, max_candidates, strategy
        )
        
        self.candidate_exporter.export_to_csv(candidates, output_file)
        
        return candidates
    
    def extract_clip_features(
        self,
        dataset: Dataset,
        output_file: str,
        max_workers: int = 1
    ) -> Dict:
        """Étape 3: Extraire les features CLIP"""
        self.logger.info(f"[STEP 3] Extracting CLIP features (workers: {max_workers})")
        
        # Extraire les embeddings
        embeddings_dict = self.clip_extractor.extract_embeddings_for_dataset(
            dataset, max_workers
        )
        
        # Construire les features
        features = self.feature_builder.build_features_for_dataset(
            dataset, embeddings_dict, max_workers
        )
        
        # Sauvegarder
        self.feature_saver.save_features(features, output_file)
        
        return {
            'embeddings': embeddings_dict,
            'features': features
        }
    
    def merge_features(
        self,
        existing_file: str,
        new_file: str,
        output_file: Optional[str] = None,
        create_backup: bool = True
    ) -> Dict:
        """Étape 4: Fusionner les features"""
        self.logger.info(f"[STEP 4] Merging features: {new_file} -> {existing_file}")
        
        return self.data_merger.merge_features(
            existing_file, new_file, output_file, create_backup
        )
    
    def train_model(
        self,
        features_file: str,
        dataset_file: str,
        agency_mapping_file: Optional[str] = None,
        test_size: float = 0.2,
        val_size: float = 0.15
    ) -> Dict:
        """Étape 5: Entraîner le modèle"""
        self.logger.info(f"[STEP 5] Training model")
        
        return self.model_trainer.train_ensemble(
            features_file, dataset_file, agency_mapping_file, test_size, val_size
        )
    
    def run_full_pipeline(
        self,
        csv_path: str,
        output_dir: Optional[str] = None,
        steps: Optional[List[PipelineStep]] = None
    ) -> Dict:
        """
        Exécute le pipeline complet
        
        Args:
            csv_path: Chemin vers le CSV source
            output_dir: Répertoire de sortie (si None, utilise config.paths.output_dir)
            steps: Liste des étapes à exécuter (si None, exécute toutes)
        
        Returns:
            Dict avec les résultats de chaque étape
        """
        if output_dir is None:
            output_dir = self.config.paths.output_dir
        
        if steps is None:
            steps = list(PipelineStep)
        
        results = {}
        
        # Étape 1: Construire le dataset
        if PipelineStep.BUILD_DATASET in steps:
            dataset = self.build_dataset_from_csv(
                csv_path,
                output_file=f"{output_dir}/dataset.json",
                check_images=True
            )
            results['dataset'] = dataset
        
        # Étape 2: Générer des candidats (si nécessaire)
        if PipelineStep.GENERATE_CANDIDATES in steps:
            # Cette étape nécessite des listings et existing_pairs
            # À implémenter selon les besoins
            pass
        
        # Étape 3: Extraire les features CLIP
        if PipelineStep.EXTRACT_FEATURES in steps:
            if 'dataset' not in results:
                # Charger le dataset si pas encore créé
                import json
                with open(f"{output_dir}/dataset.json", 'r', encoding='utf-8') as f:
                    dataset_data = json.load(f)
                from models import Dataset
                dataset = Dataset(**dataset_data)
            else:
                dataset = results['dataset']
            
            clip_results = self.extract_clip_features(
                dataset,
                output_file=f"{output_dir}/features_clip_individual.json",
                max_workers=1
            )
            results['clip_features'] = clip_results
        
        # Étape 4: Fusionner les données (si nécessaire)
        if PipelineStep.MERGE_DATA in steps:
            # À implémenter selon les besoins
            pass
        
        # Étape 5: Entraîner le modèle
        if PipelineStep.TRAIN_MODEL in steps:
            training_results = self.train_model(
                features_file=f"{output_dir}/features_clip_individual.json",
                dataset_file=f"{output_dir}/dataset.json"
            )
            results['training'] = training_results
        
        return results
    
    def _save_dataset(self, dataset: Dataset, output_file: str):
        """Sauvegarde un dataset"""
        import json
        from pathlib import Path
        
        Path(output_file).parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_file, 'w', encoding='utf-8') as f:
            dataset_dict = dataset.model_dump(mode='json', exclude_none=False, exclude_unset=False)
            json.dump(dataset_dict, f, indent=2, ensure_ascii=False, default=str)
        
        self.logger.info(f"Dataset saved to {output_file}")
    
    def process(self, csv_path: str, output_dir: Optional[str] = None, steps: Optional[List[PipelineStep]] = None) -> Dict:
        """Process principal"""
        return self.run_full_pipeline(csv_path, output_dir, steps)

