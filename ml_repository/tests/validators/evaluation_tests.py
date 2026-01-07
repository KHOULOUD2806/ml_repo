"""
Evaluation validation tests
"""
import numpy as np
from utils.logging_utils import setup_logger
from evaluation.metrics import (
    calculate_metrics,
    calculate_accuracy,
    calculate_precision,
    calculate_recall,
    calculate_f1
)
from evaluation.feature_importance import get_feature_importance

logger = setup_logger("validate_repo", level="INFO")


def test_evaluation():
    """Test evaluation functions"""
    logger.info("=" * 60)
    logger.info("Testing evaluation...")
    logger.info("=" * 60)
    
    try:
        y_true = np.array([0, 1, 2, 0, 1])
        y_pred = np.array([0, 1, 2, 0, 1])
        y_proba = np.random.rand(5, 3)
        y_proba = y_proba / y_proba.sum(axis=1, keepdims=True)
        
        metrics = calculate_metrics(y_true, y_pred, y_proba)
        assert 'accuracy' in metrics
        assert isinstance(metrics, dict)
        
        accuracy = calculate_accuracy(y_true, y_pred)
        assert isinstance(accuracy, float)
        assert 0 <= accuracy <= 1
        logger.info("✅ Evaluation functions")
        
        return True, []
    except Exception as e:
        logger.error(f"❌ Evaluation test failed: {e}")
        return False, [str(e)]

