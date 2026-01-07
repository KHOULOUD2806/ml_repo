"""
Numpy array saving utilities
"""
import numpy as np
from utils.s3_utils import S3Client
from utils.logging_utils import setup_logger
from utils.statics import S3_PATH_DATA

logger = setup_logger("array_saver", level="INFO")


def save_arrays_to_s3(X_train, y_train, X_test, y_test, s3_client: S3Client, run_path: str) -> bool:
    """Save numpy arrays to S3"""
    try:
        return all([
            s3_client.upload_npy(X_train, f"{run_path}/{S3_PATH_DATA}/X_train.npy"),
            s3_client.upload_npy(y_train, f"{run_path}/{S3_PATH_DATA}/y_train.npy"),
            s3_client.upload_npy(X_test, f"{run_path}/{S3_PATH_DATA}/X_test.npy"),
            s3_client.upload_npy(y_test, f"{run_path}/{S3_PATH_DATA}/y_test.npy")
        ])
    except Exception as e:
        logger.error(f"Error saving numpy arrays: {e}")
        return False

