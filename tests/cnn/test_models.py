"""
CNN model tests
"""
import torch
import numpy as np
from utils.logging_utils import setup_logger

logger = setup_logger("test_cnn", level="INFO")


def test_cnn_models():
    """Test CNN models initialization"""
    logger.info("=" * 60)
    logger.info("Testing CNN models...")
    try:
        from models.cnn.cnn_model import CNNModel
        from models.cnn.cnn_2nx512_model import CNN2Nx512Model
        
        cnn_model = CNNModel()
        assert cnn_model.model is None, "Model should be None before fit"
        assert cnn_model.device in ["cpu", "cuda"], f"Invalid device: {cnn_model.device}"
        
        cnn_2nx512 = CNN2Nx512Model(metadata_dim=28, max_images=10)
        assert cnn_2nx512.model is None, "Model should be None before fit"
        assert cnn_2nx512.metadata_dim == 28
        assert cnn_2nx512.max_images == 10
        
        logger.info("✅ CNN models initialize correctly")
        return True
    except Exception as e:
        logger.error(f"❌ CNN models error: {e}")
        return False


def test_datasets():
    """Test CNN datasets"""
    logger.info("=" * 60)
    logger.info("Testing CNN datasets...")
    try:
        from models.cnn.cnn_datasets import CNNDataset, CNNDataset2Nx512
        
        batch_size, num_images = 4, 10
        emb_a = torch.randn(batch_size, num_images, 512)
        emb_b = torch.randn(batch_size, num_images, 512)
        y = torch.randint(0, 3, (batch_size,))
        dataset = CNNDataset(emb_a, emb_b, y)
        assert len(dataset) == batch_size
        sample = dataset[0]
        assert 'listing_a_images' in sample
        assert 'listing_b_images' in sample
        assert 'label' in sample
        
        clip_emb = torch.randn(batch_size, 2, num_images, 512)
        metadata = np.random.randn(batch_size, 28)
        similarities = np.random.randn(batch_size)
        dataset_2nx512 = CNNDataset2Nx512(clip_emb, metadata, similarities, y.numpy())
        assert len(dataset_2nx512) == batch_size
        sample = dataset_2nx512[0]
        assert 'clip_embeddings' in sample
        assert 'metadata' in sample
        assert 'similarity' in sample
        assert 'label' in sample
        
        logger.info("✅ CNN datasets work correctly")
        return True
    except Exception as e:
        logger.error(f"❌ CNN datasets error: {e}")
        return False

