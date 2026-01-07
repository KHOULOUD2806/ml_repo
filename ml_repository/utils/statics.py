"""
Constants and static values used throughout the codebase
"""
# CNN Architecture constants
MAX_IMAGES = 30
CLIP_DIM = 512
CNN_FEATURE_DIM = 128
STANDARD_FEATURE_DIM = 28
COMBINED_FEATURE_DIM = 156  # 28 + 128

# Batch sizes
DEFAULT_BATCH_SIZE = 32
CNN_BATCH_SIZE = 32

# S3 Path constants
S3_PATH_MODELS = "models"
S3_PATH_DATA = "data"
S3_PATH_DATASETS = "datasets"
S3_PATH_RUNS = "runs"
S3_PATH_LISTINGS = "listings"
S3_PATH_REGISTRY = "registry"
S3_PATH_LABELS = "labels"

# Registry and Labeling constants
MIN_PATH_PARTS_FOR_VERSION = 3  # Minimum path parts to extract version (registry/<type>/v<version>)
FIRST_VERSION_NUMBER = "1"  # First version number for new models

# Model type constants
MODEL_TYPE_CATBOOST = "catboost"
MODEL_TYPE_XGBOOST = "xgboost"
MODEL_TYPE_CNN = "cnn"
MODEL_TYPE_CNN_2NX512 = "cnn_2nx512"
MODEL_TYPE_CATBOOST_CNN = "catboost_cnn_features"

# Feature names
FEATURE_NAMES = [
    'price_diff', 'price_ratio', 'sqm_diff', 'sqm_ratio', 'rooms_diff',
    'same_postal_code', 'same_city', 'same_region', 'same_source', 'same_agency', 'same_address',
    'price_a', 'price_b', 'sqm_a', 'sqm_b', 'rooms_a', 'rooms_b',
    'highest_clip_sim',
    'hungarian_top1', 'hungarian_top2', 'hungarian_top3', 'hungarian_top4', 'hungarian_top5',
    'maxpool_top1', 'maxpool_top2', 'maxpool_top3', 'maxpool_top4', 'maxpool_top5'
]

