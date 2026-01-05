"""
Import validation tests
"""
import importlib
from utils.logging_utils import setup_logger

logger = setup_logger("validate_repo", level="INFO")


def test_imports():
    """Test all critical imports"""
    logger.info("=" * 60)
    logger.info("Testing imports...")
    logger.info("=" * 60)
    
    modules_to_test = [
        ("utils.s3_utils", "S3Client"),
        ("utils.logging_utils", "setup_logger"),
        ("utils.validators", "validate_dataset"),
        ("features.metadata_features", "extract_metadata_features"),
        ("features.clip_features", "calculate_clip_similarities_hungarian"),
        ("features.builder", "build_feature_vector"),
        ("features.cnn.cnn_encoder", "CNNFeatureExtractor"),
        ("features.cnn.cnn_pair_extractor", "CNNPairFeatureExtractor"),
        ("features.cnn.cnn_2nx512_architecture", "PairClassifier2Nx512"),
        ("models.base", "BaseModel"),
        ("models.catboost.catboost_model", "CatBoostModel"),
        ("models.xgboost.xgboost_model", "XGBoostModel"),
        ("models.cnn.cnn_model", "CNNModel"),
        ("models.cnn.cnn_2nx512_model", "CNN2Nx512Model"),
        ("models.voting.voting_ensemble", "VotingEnsembleModel"),
        ("models.catboost.catboost_with_cnn_features", "CatBoostWithCNNFeatures"),
        ("data.loader", "load_features_from_s3"),
        ("data.split", "split_train_val_test"),
        ("data.preparation", "build_feature_vectors"),
        ("data.cnn", "build_cnn_data"),
        ("training.pipeline", "TrainingPipeline"),
        ("models.training", "train_models"),
        ("training.run_manager", "RunManager"),
        ("evaluation.metrics", "calculate_metrics"),
        ("evaluation.metrics", "calculate_accuracy"),
    ]
    
    failed = []
    for module_name, attr_name in modules_to_test:
        try:
            module = importlib.import_module(module_name)
            if hasattr(module, attr_name):
                logger.info(f"✅ {module_name}.{attr_name}")
            else:
                logger.error(f"❌ {module_name}.{attr_name} - Attribute not found")
                failed.append(f"{module_name}.{attr_name}")
        except Exception as e:
            logger.error(f"❌ {module_name}.{attr_name} - {str(e)}")
            failed.append(f"{module_name}.{attr_name}")
    
    return len(failed) == 0, failed

