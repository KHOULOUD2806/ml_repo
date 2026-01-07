"""
CNN import tests
"""
import torch
from utils.logging_utils import setup_logger

logger = setup_logger("test_cnn", level="INFO")


def test_imports():
    """Test all imports"""
    logger.info("=" * 60)
    logger.info("Testing imports...")
    try:
        from features.cnn.cnn_encoder import CNNFeatureExtractor
        from features.cnn.cnn_pair_extractor import CNNPairFeatureExtractor
        from features.cnn.cnn_2nx512_architecture import PairClassifier2Nx512
        from features.cnn.cnn_utils import prepare_cnn_embeddings, prepare_2nx512_embeddings
        from features.cnn.cnn_feature_extractor import extract_cnn_features, build_combined_features
        from models.cnn.cnn_model import CNNModel
        from models.cnn.cnn_2nx512_model import CNN2Nx512Model
        from models.cnn.cnn_datasets import CNNDataset, CNNDataset2Nx512
        from models.cnn.cnn_training import train_cnn_epoch, predict_cnn_batch
        from models.cnn.cnn_2nx512_training import train_2nx512_epoch, predict_2nx512_batch
        from models.catboost.catboost_config import get_catboost_params
        from models.catboost.catboost_with_cnn_features import CatBoostWithCNNFeatures
        from models.cnn.cnn_trainer import train_cnn_with_catboost
        logger.info("✅ All imports successful")
        return True
    except Exception as e:
        logger.error(f"❌ Import error: {e}")
        import traceback
        logger.error(traceback.format_exc())
        return False

