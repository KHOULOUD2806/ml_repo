"""
Features module - Feature extraction utilities
"""
from features.metadata_features import extract_metadata_features
from features.clip_features import calculate_clip_similarities_hungarian
from features.cnn import prepare_cnn_embeddings, CNNPairFeatureExtractor

# Lazy import to avoid circular dependency
def build_feature_vector(feat, s3_client, load_embeddings=True):
    """Lazy import to avoid circular dependency"""
    from features.builder import build_feature_vector as _build_feature_vector
    return _build_feature_vector(feat, s3_client, load_embeddings)

__all__ = ['extract_metadata_features', 'calculate_clip_similarities_hungarian', 'build_feature_vector',
            'prepare_cnn_embeddings', 'CNNPairFeatureExtractor']

