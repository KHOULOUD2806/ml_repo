"""
CNN architecture tests
"""
import torch
from utils.logging_utils import setup_logger

logger = setup_logger("test_cnn", level="INFO")


def test_cnn_encoder():
    """Test CNN encoder"""
    logger.info("=" * 60)
    logger.info("Testing CNN encoder...")
    try:
        from features.cnn.cnn_encoder import CNNFeatureExtractor
        encoder = CNNFeatureExtractor(clip_dim=512, num_filters=256, num_layers=4)
        batch_size, num_images = 4, 10
        test_input = torch.randn(batch_size, num_images, 512)
        output = encoder(test_input)
        assert output.shape == (batch_size, 128), f"Expected (4, 128), got {output.shape}"
        logger.info("✅ CNN encoder works correctly")
        return True
    except Exception as e:
        logger.error(f"❌ CNN encoder error: {e}")
        return False


def test_cnn_architectures():
    """Test CNN architectures"""
    logger.info("=" * 60)
    logger.info("Testing CNN architectures...")
    try:
        from features.cnn.cnn_pair_extractor import CNNPairFeatureExtractor
        from features.cnn.cnn_2nx512_architecture import PairClassifier2Nx512
        
        pair_extractor = CNNPairFeatureExtractor(clip_dim=512, use_classifier=True)
        batch_size, num_images = 4, 10
        emb_a = torch.randn(batch_size, num_images, 512)
        emb_b = torch.randn(batch_size, num_images, 512)
        output = pair_extractor(emb_a, emb_b)
        assert output.shape == (batch_size, 3), f"Expected (4, 3), got {output.shape}"
        
        pair_extractor.use_classifier = False
        output = pair_extractor(emb_a, emb_b)
        assert output.shape == (batch_size, 128), f"Expected (4, 128), got {output.shape}"
        
        classifier_2nx512 = PairClassifier2Nx512(metadata_dim=28, max_images=10, num_classes=3)
        clip_emb = torch.randn(batch_size, 2, 10, 512)
        metadata = torch.randn(batch_size, 28)
        similarity = torch.randn(batch_size)
        output = classifier_2nx512(clip_emb, metadata, similarity)
        assert output.shape == (batch_size, 3), f"Expected (4, 3), got {output.shape}"
        
        logger.info("✅ CNN architectures work correctly")
        return True
    except Exception as e:
        logger.error(f"❌ CNN architectures error: {e}")
        return False

