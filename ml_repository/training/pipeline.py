"""
Training pipeline - orchestrates the entire training process
"""
from typing import Dict, List, Optional
from data.preparation import prepare_training_data, prepare_cnn_data
from training.config_builder import build_training_config
from training.run_manager import RunManager
from models.training import train_models, ModelTrainingOrchestrator
from models import ModelRegistry
from utils.s3_utils import S3Client
from utils.logging_utils import setup_logger

logger = setup_logger("training_pipeline", level="INFO")


class TrainingPipeline:
    """Main training pipeline"""
    
    def __init__(self, s3_client: S3Client, register_models: bool = True):
        self.s3_client = s3_client
        self.run_manager = RunManager(s3_client)
        self.model_registry = ModelRegistry(s3_client) if register_models else None
    
    def train(self, features_s3_path: str, models: Optional[List[str]] = None,
              test_size: float = 0.2, random_state: int = 42,
              register_models: bool = True) -> Dict:
        """Run training pipeline"""
        logger.info("=" * 60)
        logger.info("Training Pipeline")
        logger.info("=" * 60)
        
        features, X, X_train, y_train, X_val, y_val, X_test, y_test, label_counts_all = \
            prepare_training_data(self.s3_client, features_s3_path, test_size, random_state)
        
        cnn_data, cnn_2nx512_data = prepare_cnn_data(
            features, models, self.s3_client, test_size, random_state
        )
        models_to_train = models or ["catboost", "xgboost", "ensemble"]
        
        config = build_training_config(features_s3_path, X, X_train, X_val, X_test,
                                      test_size, random_state, label_counts_all)
        self.run_manager.save_config(config)
        
        # Train models using orchestrator to get access to trained models
        orchestrator = ModelTrainingOrchestrator(self.run_manager)
        results = orchestrator.train_models(models_to_train, X_train, y_train, X_val, y_val,
                                            X_test, y_test, label_counts_all,
                                            cnn_data, cnn_2nx512_data)
        self.run_manager.save_metrics(results)
        
        # Register models in registry if enabled
        if register_models and self.model_registry:
            self._register_trained_models(orchestrator, results, models_to_train)
        
        return {"run_id": self.run_manager.run_id, "results": results}
    
    def _register_trained_models(self, orchestrator: ModelTrainingOrchestrator,
                                 results: Dict, models_to_train: List[str]):
        """Register trained models in the model registry"""
        logger.info("=" * 60)
        logger.info("Registering models in Model Registry")
        logger.info("=" * 60)
        
        # Map model types to registry names
        registry_names = {
            "catboost": "catboost",
            "xgboost": "xgboost",
            "cnn": "cnn",
            "cnn_2nx512": "cnn-2nx512",
            "ensemble": "voting-ensemble"
        }
        
        for model_type in models_to_train:
            if model_type not in results:
                continue
            
            registry_name = registry_names.get(model_type, model_type)
            metrics = results[model_type]
            
            # Handle ensemble differently (no .pkl file)
            if model_type == "ensemble":
                config_path = f"{self.run_manager.run_path}/models/ensemble_config.json"
                # For ensemble, use config_path as model_path
                model_path = config_path
            else:
                model_path = f"{self.run_manager.run_path}/models/{model_type}.pkl"
                config_path = None
            
            # Register in registry
            try:
                registry_path = self.model_registry.register_model(
                    model_type=registry_name,
                    model_path=model_path,
                    metrics=metrics,
                    run_id=self.run_manager.run_id,
                    deploy=False,
                    config_path=config_path if model_type == "ensemble" else None
                )
                logger.info(f"Registered {model_type} to {registry_path}")
            except Exception as e:
                logger.error(f"Failed to register {model_type}: {e}")
