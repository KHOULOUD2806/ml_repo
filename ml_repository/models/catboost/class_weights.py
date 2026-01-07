"""
Class weights calculation utilities
"""
from collections import Counter


def calculate_class_weights(label_counts: Counter) -> list:
    """Calculate class weights for imbalanced datasets"""
    total = sum(label_counts.values())
    num_classes = len(label_counts)
    weights = [total / (num_classes * count) for count in label_counts.values()]
    return weights

