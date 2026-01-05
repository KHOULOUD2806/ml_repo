"""
Train/test/val split utilities
"""
from typing import Tuple
from collections import Counter
import numpy as np
from sklearn.model_selection import train_test_split
from utils.logging_utils import setup_logger

logger = setup_logger("data_split", level="INFO")


def split_train_val_test(
    X: np.ndarray,
    y: np.ndarray,
    test_size: float = 0.2,
    val_size: float = 0.15,
    random_state: int = 42
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, Counter]:
    """
    Split data into train/val/test (68/12/20) - same as original 94.76% script
    Returns: X_train, y_train, X_val, y_val, X_test, y_test, label_counts_all
    """
    # Calculate label_counts on ALL data (before split)
    label_counts_all = Counter(y)
    logger.info(f"Label counts (all data): {dict(label_counts_all)}")
    
    # First split: 80% for train+val, 20% for test
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    logger.info(f"  Train+Val: {len(X_train_val)}, Test: {len(X_test)}")
    
    # Second split: 85% of (train+val) for train, 15% for val
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val, y_train_val, test_size=val_size, random_state=random_state, stratify=y_train_val
    )
    logger.info(f"  Train: {len(X_train)}, Validation: {len(X_val)}, Test: {len(X_test)}")
    
    return X_train, y_train, X_val, y_val, X_test, y_test, label_counts_all

