"""
Data operations validation tests
"""
import numpy as np
from utils.logging_utils import setup_logger
from data.split import split_train_val_test

logger = setup_logger("validate_repo", level="INFO")


def test_data_operations():
    """Test data loading and splitting"""
    logger.info("=" * 60)
    logger.info("Testing data operations...")
    logger.info("=" * 60)
    
    try:
        X = np.random.randn(100, 28)
        y = np.random.randint(0, 3, 100)
        
        X_train, y_train, X_val, y_val, X_test, y_test, label_counts = \
            split_train_val_test(X, y, test_size=0.2, random_state=42)
        
        assert len(X_train) + len(X_val) + len(X_test) == 100
        assert len(y_train) + len(y_val) + len(y_test) == 100
        assert isinstance(label_counts, dict)
        logger.info("✅ Data splitting")
        
        return True, []
    except Exception as e:
        logger.error(f"❌ Data operations test failed: {e}")
        return False, [str(e)]

