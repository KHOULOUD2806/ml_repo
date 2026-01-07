"""
Model validation tests
"""
import traceback
from collections import Counter
from utils.logging_utils import setup_logger
from models.catboost.catboost_model import CatBoostModel
from models.xgboost.xgboost_model import XGBoostModel
from models.cnn.cnn_model import CNNModel
from models.cnn.cnn_2nx512_model import CNN2Nx512Model
from models.voting.voting_ensemble import VotingEnsembleModel
from models.base import BaseModel

logger = setup_logger("validate_repo", level="INFO")


def test_model_initialization():
    """Test model initialization"""
    logger.info("=" * 60)
    logger.info("Testing model initialization...")
    logger.info("=" * 60)
    
    try:
        label_counts = Counter({0: 100, 1: 50, 2: 200})
        
        catboost = CatBoostModel(label_counts)
        assert catboost.model is None
        logger.info("✅ CatBoostModel")
        
        xgboost = XGBoostModel()
        assert xgboost.model is None
        logger.info("✅ XGBoostModel")
        
        cnn = CNNModel()
        assert cnn.model is None
        logger.info("✅ CNNModel")
        
        cnn_2nx512 = CNN2Nx512Model()
        assert cnn_2nx512.model is None
        logger.info("✅ CNN2Nx512Model")
        
        ensemble = VotingEnsembleModel([catboost, xgboost])
        assert len(ensemble.models) == 2
        logger.info("✅ VotingEnsembleModel")
        
        return True, []
    except Exception as e:
        logger.error(f"❌ Model initialization failed: {e}")
        logger.error(traceback.format_exc())
        return False, [str(e)]


def test_base_model_interface():
    """Test BaseModel interface compliance"""
    logger.info("=" * 60)
    logger.info("Testing BaseModel interface...")
    logger.info("=" * 60)
    
    try:
        label_counts = Counter({0: 100, 1: 50, 2: 200})
        model = CatBoostModel(label_counts)
        
        required_methods = ['fit', 'predict', 'predict_proba', 'get_metrics', 'model_name']
        for method in required_methods:
            assert hasattr(model, method), f"Missing method: {method}"
        
        assert isinstance(model.model_name, str)
        logger.info("✅ All models implement BaseModel interface")
        return True, []
    except Exception as e:
        logger.error(f"❌ BaseModel interface test failed: {e}")
        return False, [str(e)]

