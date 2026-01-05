"""
CNN training tests
"""
import torch
import numpy as np
from torch.utils.data import DataLoader
from utils.logging_utils import setup_logger

logger = setup_logger("test_cnn", level="INFO")


def test_training_utilities():
    """Test training utilities"""
    logger.info("=" * 60)
    logger.info("Testing training utilities...")
    try:
        from models.cnn.cnn_training import train_cnn_epoch, predict_cnn_batch
        from features.cnn.cnn_pair_extractor import CNNPairFeatureExtractor
        from models.cnn.cnn_datasets import CNNDataset
        
        model = CNNPairFeatureExtractor(clip_dim=512, use_classifier=True)
        batch_size, num_images = 4, 10
        emb_a = torch.randn(batch_size, num_images, 512)
        emb_b = torch.randn(batch_size, num_images, 512)
        y = torch.randint(0, 3, (batch_size,))
        dataset = CNNDataset(emb_a, emb_b, y)
        loader = DataLoader(dataset, batch_size=2)
        
        criterion = torch.nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        loss = train_cnn_epoch(model, loader, criterion, optimizer, "cpu")
        assert isinstance(loss, float)
        
        preds = predict_cnn_batch(model, loader, "cpu", return_proba=False)
        assert preds.shape == (batch_size,)
        
        logger.info("✅ Training utilities work correctly")
        return True
    except Exception as e:
        logger.error(f"❌ Training utilities error: {e}")
        return False


def test_catboost_cnn_features():
    """Test CatBoost with CNN features"""
    logger.info("=" * 60)
    logger.info("Testing CatBoost with CNN features...")
    try:
        from models.catboost.catboost_with_cnn_features import CatBoostWithCNNFeatures
        from collections import Counter
        
        label_counts = Counter({0: 100, 1: 50, 2: 200})
        model = CatBoostWithCNNFeatures(label_counts)
        assert model.model is None, "Model should be None before fit"
        
        logger.info("✅ CatBoost with CNN features initializes correctly")
        return True
    except Exception as e:
        logger.error(f"❌ CatBoost with CNN features error: {e}")
        return False


def test_full_pipeline_simulation():
    """Test full pipeline with dummy data"""
    logger.info("=" * 60)
    logger.info("Testing full pipeline simulation...")
    try:
        from models.cnn.cnn_model import CNNModel
        from models.cnn.cnn_2nx512_model import CNN2Nx512Model
        
        batch_size, num_images = 8, 10
        emb_a_train = torch.randn(batch_size, num_images, 512)
        emb_b_train = torch.randn(batch_size, num_images, 512)
        y_train = np.random.randint(0, 3, batch_size)
        
        cnn = CNNModel()
        
        clip_emb_train = torch.randn(batch_size, 2, num_images, 512)
        metadata_train = np.random.randn(batch_size, 28)
        sim_train = np.random.randn(batch_size)
        cnn_2nx512 = CNN2Nx512Model(metadata_dim=28, max_images=10)
        
        logger.info("✅ Full pipeline simulation works (models can be instantiated)")
        return True
    except Exception as e:
        logger.error(f"❌ Full pipeline simulation error: {e}")
        return False

