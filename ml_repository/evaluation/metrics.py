"""
All metrics calculation functions in one file
"""
from typing import Dict, List
import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
)


def calculate_accuracy(y_true, y_pred) -> float:
    """Calculate accuracy score"""
    return float(accuracy_score(y_true, y_pred))


def calculate_class_accuracy(y_true, y_pred, class_id: int) -> Dict:
    """Calculate accuracy for a specific class"""
    mask = y_true == class_id
    if mask.sum() == 0:
        return {"accuracy": 0.0, "support": 0}
    
    class_pred = y_pred[mask]
    class_true = y_true[mask]
    accuracy = accuracy_score(class_true, class_pred)
    
    return {
        "accuracy": float(accuracy),
        "support": int(mask.sum())
    }


def calculate_precision(y_true, y_pred, average=None) -> List[float]:
    """Calculate precision score(s)"""
    precision = precision_score(y_true, y_pred, average=average, zero_division=0)
    if average is None:
        return precision.tolist()
    return float(precision)


def calculate_recall(y_true, y_pred, average=None) -> List[float]:
    """Calculate recall score(s)"""
    recall = recall_score(y_true, y_pred, average=average, zero_division=0)
    if average is None:
        return recall.tolist()
    return float(recall)


def calculate_f1(y_true, y_pred, average=None) -> List[float]:
    """Calculate F1 score(s)"""
    f1 = f1_score(y_true, y_pred, average=average, zero_division=0)
    if average is None:
        return f1.tolist()
    return float(f1)


def calculate_confusion_matrix(y_true, y_pred) -> List[List[int]]:
    """Calculate confusion matrix"""
    cm = confusion_matrix(y_true, y_pred)
    return cm.tolist()


def calculate_metrics(y_true, y_pred, y_proba=None) -> Dict:
    """Calculate all metrics for a model"""
    metrics = {
        "accuracy": calculate_accuracy(y_true, y_pred),
        "precision": calculate_precision(y_true, y_pred),
        "recall": calculate_recall(y_true, y_pred),
        "f1_score": calculate_f1(y_true, y_pred),
        "confusion_matrix": calculate_confusion_matrix(y_true, y_pred)
    }
    
    if y_proba is not None:
        metrics["probabilities"] = y_proba.tolist()
    
    return metrics

