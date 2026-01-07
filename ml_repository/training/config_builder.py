"""
Training configuration builder
"""
from typing import Dict
from collections import Counter


def build_training_config(features_s3_path: str, X, X_train, X_val, X_test,
                         test_size: float, random_state: int,
                         label_counts_all: Counter) -> Dict:
    """Build training configuration dict"""
    return {
        "features_s3_path": features_s3_path,
        "test_size": test_size,
        "random_state": random_state,
        "total_samples": int(len(X)),
        "train_samples": int(len(X_train)),
        "val_samples": int(len(X_val)),
        "test_samples": int(len(X_test)),
        "label_distribution": {int(k): int(v) for k, v in label_counts_all.items()}
    }
