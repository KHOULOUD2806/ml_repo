"""
Run management for training experiments
"""
from typing import Dict
import numpy as np
from datetime import datetime
from utils.s3_utils import S3Client
from utils.logging_utils import setup_logger

logger = setup_logger("run_manager", level="INFO")


class RunManager:
    """Manages training runs and saves to S3"""
    
    def __init__(self, s3_client: S3Client, s3_prefix: str = "deduplication/runs"):
        self.s3_client = s3_client
        self.s3_prefix = s3_prefix
        self.run_id = f"run_{datetime.now().strftime('%Y%m%dT%H%M%SZ')}"
        self.run_path = f"{s3_prefix}/{self.run_id}"
    
    def save_config(self, config: Dict) -> bool:
        """Save run configuration to S3"""
        config_path = f"{self.run_path}/config.json"
        config["run_id"] = self.run_id
        config["created_at"] = datetime.now().isoformat()
        return self.s3_client.upload_json(config, config_path)
    
    def save_metrics(self, metrics: Dict) -> bool:
        """Save training metrics to S3"""
        metrics_path = f"{self.run_path}/outputs/metrics.json"
        metrics["run_id"] = self.run_id
        metrics["timestamp"] = datetime.now().isoformat()
        return self.s3_client.upload_json(metrics, metrics_path)
    
    def save_predictions(self, y_test: np.ndarray, y_pred: np.ndarray) -> bool:
        """Save test predictions to S3"""
        predictions = [
            {"true_label": int(true), "predicted_label": int(pred)}
            for true, pred in zip(y_test, y_pred)
        ]
        predictions_path = f"{self.run_path}/outputs/predictions.jsonl"
        return self.s3_client.upload_jsonl(predictions, predictions_path)
    
    def save_numpy_arrays(self, X_train, y_train, X_test, y_test) -> bool:
        """Save numpy arrays to S3"""
        from training.array_saver import save_arrays_to_s3
        return save_arrays_to_s3(X_train, y_train, X_test, y_test, self.s3_client, self.run_path)
    
    def save_model(self, model, model_type: str) -> bool:
        """Save model to S3"""
        from models.io import save_model_to_s3
        return save_model_to_s3(model, model_type, self.s3_client, self.run_path)

