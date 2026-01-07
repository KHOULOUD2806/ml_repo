"""
Model training orchestrator - uses trainer classes for each model type
"""
from typing import Dict, List, Tuple, Optional, TYPE_CHECKING
from models.voting.voting_ensemble import VotingEnsembleModel
from models.cnn.cnn_trainer import train_cnn_with_catboost
from models.training.trainers import (
    CatBoostTrainer, XGBoostTrainer, CNNTrainer, CNN2Nx512Trainer
)
from collections import Counter

if TYPE_CHECKING:
    from training.run_manager import RunManager


class ModelTrainingOrchestrator:
    """Orchestrates training of multiple models using trainer classes"""
    
    def __init__(self, run_manager: 'RunManager'):
        self.run_manager = run_manager
        self.trainers = {
            'catboost': CatBoostTrainer(),
            'xgboost': XGBoostTrainer(),
            'cnn': CNNTrainer(),
            'cnn_2nx512': CNN2Nx512Trainer(),
        }
        self.trained_models = {}
    
    def train_models(self, models_to_train: List[str], X_train, y_train, X_val, y_val,
                    X_test, y_test, label_counts_all: Counter,
                    cnn_data: Optional[Tuple] = None, 
                    cnn_2nx512_data: Optional[Tuple] = None) -> Dict:
        """Train requested models and return results"""
        results = {}
        
        # Train CNN + CatBoost if requested
        if "catboost_cnn_features" in models_to_train and cnn_data:
            cnn_results = train_cnn_with_catboost(cnn_data, X_train, y_train, X_val, y_val,
                                                 X_test, y_test, label_counts_all, self.run_manager)
            results.update(cnn_results)
            self.trained_models['cnn'] = cnn_results.get("cnn_model")
        
        # Train individual models
        if "catboost" in models_to_train:
            trainer = self.trainers['catboost']
            model, metrics = trainer.train(X_train, y_train, X_val, y_val, X_test, y_test,
                                          self.run_manager, label_counts=label_counts_all)
            results['catboost'] = metrics
            self.trained_models['catboost'] = model
        
        if "xgboost" in models_to_train:
            trainer = self.trainers['xgboost']
            model, metrics = trainer.train(X_train, y_train, X_val, y_val, X_test, y_test,
                                          self.run_manager)
            results['xgboost'] = metrics
            self.trained_models['xgboost'] = model
        
        if "cnn" in models_to_train and cnn_data and 'cnn' not in self.trained_models:
            trainer = self.trainers['cnn']
            model, metrics = trainer.train(X_train, y_train, X_val, y_val, X_test, y_test,
                                          self.run_manager, cnn_data=cnn_data)
            results['cnn'] = metrics
            self.trained_models['cnn'] = model
        
        if "cnn_2nx512" in models_to_train and cnn_2nx512_data:
            trainer = self.trainers['cnn_2nx512']
            model, metrics = trainer.train(X_train, y_train, X_val, y_val, X_test, y_test,
                                          self.run_manager, cnn_2nx512_data=cnn_2nx512_data)
            results['cnn_2nx512'] = metrics
            self.trained_models['cnn_2nx512'] = model
        
        # Train ensemble if requested
        if "ensemble" in models_to_train:
            ensemble_models = [m for m in self.trained_models.values() if m is not None]
            if len(ensemble_models) >= 2:
                ensemble = VotingEnsembleModel(ensemble_models)
                ensemble.fit(X_train, y_train, X_val, y_val)
                results['ensemble'] = ensemble.get_metrics(X_test, y_test)
                self.trained_models['ensemble'] = ensemble
                # Save ensemble configuration (weights and model types)
                self._save_ensemble_config(ensemble, ensemble_models)
        
        return results
    
    def _save_ensemble_config(self, ensemble: VotingEnsembleModel, component_models: List):
        """Save ensemble configuration to S3"""
        import json
        from utils.s3_utils import S3Client
        
        config = {
            "weights": ensemble.weights.tolist() if hasattr(ensemble.weights, 'tolist') else list(ensemble.weights),
            "component_models": [m.model_name if hasattr(m, 'model_name') else str(type(m).__name__) 
                               for m in component_models],
            "num_models": len(component_models)
        }
        
        config_path = f"{self.run_manager.run_path}/models/ensemble_config.json"
        self.run_manager.s3_client.upload_json(config, config_path)


def train_models(models_to_train: List[str], X_train, y_train, X_val, y_val,
                 X_test, y_test, label_counts_all: Counter, run_manager: 'RunManager',
                 cnn_data: Optional[Tuple] = None, cnn_2nx512_data: Optional[Tuple] = None) -> Dict:
    """Train requested models and return results (wrapper function)"""
    orchestrator = ModelTrainingOrchestrator(run_manager)
    return orchestrator.train_models(models_to_train, X_train, y_train, X_val, y_val,
                                     X_test, y_test, label_counts_all,
                                     cnn_data, cnn_2nx512_data)
