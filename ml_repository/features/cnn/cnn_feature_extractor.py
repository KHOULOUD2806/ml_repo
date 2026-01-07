"""
CNN feature extraction for combining with CatBoost features
Optimized: creates one big tensor instead of calling model each time
"""
from typing import List, Dict, Tuple
import numpy as np
import torch
from torch.utils.data import DataLoader
from features.cnn.cnn_pair_extractor import CNNPairFeatureExtractor
from features.cnn.cnn_dataset import CNNDatasetForFeatures
from utils.statics import CNN_BATCH_SIZE, CNN_FEATURE_DIM, STANDARD_FEATURE_DIM, COMBINED_FEATURE_DIM


def extract_cnn_features(model: CNNPairFeatureExtractor, embeddings_a: torch.Tensor, 
                        embeddings_b: torch.Tensor, device: str = "cpu", 
                        batch_size: int = CNN_BATCH_SIZE) -> np.ndarray:
    """Extract CNN features (128D) from trained CNN model - optimized version"""
    model.eval()
    model.to(device)
    
    # Temporarily disable classifier to extract features
    original_use_classifier = model.use_classifier
    model.use_classifier = False
    
    # Create dataset and loader
    dataset = CNNDatasetForFeatures(embeddings_a, embeddings_b)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    
    # Pre-allocate output tensor for efficiency
    num_samples = len(embeddings_a)
    all_features = torch.zeros((num_samples, CNN_FEATURE_DIM), device=device)
    
    # Process all batches and fill pre-allocated tensor
    start_idx = 0
    with torch.no_grad():
        for batch in loader:
            listing_a = batch['listing_a_images'].to(device)
            listing_b = batch['listing_b_images'].to(device)
            # Extract features (without classifier)
            features = model(listing_a, listing_b)  # (B, 128)
            batch_size_actual = features.shape[0]
            all_features[start_idx:start_idx + batch_size_actual] = features
            start_idx += batch_size_actual
    
    # Restore original classifier setting
    model.use_classifier = original_use_classifier
    
    return all_features.cpu().numpy()  # (N, 128)


def build_combined_features(cnn_features: np.ndarray, standard_features: np.ndarray) -> np.ndarray:
    """Combine CNN features (128D) with standard features (28D) = 156D total"""
    assert cnn_features.shape[1] == CNN_FEATURE_DIM, f"Expected CNN features dim {CNN_FEATURE_DIM}, got {cnn_features.shape[1]}"
    assert standard_features.shape[1] == STANDARD_FEATURE_DIM, f"Expected standard features dim {STANDARD_FEATURE_DIM}, got {standard_features.shape[1]}"
    combined = np.hstack([standard_features, cnn_features])
    assert combined.shape[1] == COMBINED_FEATURE_DIM, f"Expected combined dim {COMBINED_FEATURE_DIM}, got {combined.shape[1]}"
    return combined
