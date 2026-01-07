"""
CNN integration tests
"""
from tests.cnn.test_imports import test_imports
from tests.cnn.test_architectures import test_cnn_encoder, test_cnn_architectures
from tests.cnn.test_models import test_cnn_models, test_datasets
from tests.cnn.test_features import test_feature_extraction
from tests.cnn.test_training import test_training_utilities, test_catboost_cnn_features, test_full_pipeline_simulation

__all__ = [
    'test_imports',
    'test_cnn_encoder', 'test_cnn_architectures',
    'test_cnn_models', 'test_datasets',
    'test_feature_extraction',
    'test_training_utilities', 'test_catboost_cnn_features', 'test_full_pipeline_simulation',
]

