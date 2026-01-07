"""
Component tests - all component test functions
"""
from tests.components.test_imports import test_imports
from tests.components.test_features import test_metadata_features, test_clip_features, test_feature_builder
from tests.components.test_data import test_data_split
from tests.components.test_models import test_models_initialization, test_base_model_interface, test_ensemble_optimization
from tests.components.test_evaluation import test_evaluation
from tests.components.test_training import test_run_manager, test_pipeline_initialization

__all__ = [
    'test_imports',
    'test_metadata_features', 'test_clip_features', 'test_feature_builder',
    'test_data_split',
    'test_models_initialization', 'test_base_model_interface', 'test_ensemble_optimization',
    'test_evaluation',
    'test_run_manager', 'test_pipeline_initialization',
]

