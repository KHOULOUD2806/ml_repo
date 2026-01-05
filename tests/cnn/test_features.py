"""
CNN feature extraction tests
"""
import torch
import numpy as np
from utils.logging_utils import setup_logger

logger = setup_logger("test_cnn", level="INFO")


def test_feature_extraction():
    """Test CNN feature extraction"""
    logger.info("=" * 60)
    logger.info("Testing CNN feature extraction...")
    try:
        from features.cnn.cnn_feature_extractor import extract_cnn_features, build_combined_features
        from features.cnn.cnn_pair_extractor import CNNPairFeatureExtractor
        
        model = CNNPairFeatureExtractor(clip_dim=512, use_classifier=False)
        batch_size, num_images = 4, 10
        emb_a = torch.randn(batch_size, num_images, 512)
        emb_b = torch.randn(batch_size, num_images, 512)
        
        features = extract_cnn_features(model, emb_a, emb_b, device="cpu", batch_size=2)
        assert features.shape == (batch_size, 128), f"Expected (4, 128), got {features.shape}"
        
        standard_features = np.random.randn(batch_size, 28)
        combined = build_combined_features(features, standard_features)
        assert combined.shape == (batch_size, 156), f"Expected (4, 156), got {combined.shape}"
        
        logger.info("✅ CNN feature extraction works correctly")
        return True
    except Exception as e:
        logger.error(f"❌ CNN feature extraction error: {e}")
        return False

