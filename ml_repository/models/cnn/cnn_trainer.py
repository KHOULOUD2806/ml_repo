"""
CNN-specific training logic - CNN training bundled with CNN models
"""
from typing import Dict, Tuple, TYPE_CHECKING
from models.cnn.cnn_model import CNNModel
from models.catboost.catboost_with_cnn_features import CatBoostWithCNNFeatures
from features.cnn.cnn_feature_extractor import extract_cnn_features, build_combined_features
from collections import Counter

if TYPE_CHECKING:
    from training.run_manager import RunManager


def train_cnn_with_catboost(cnn_data: Tuple, X_train, y_train, X_val, y_val,
                            X_test, y_test, label_counts_all: Counter,
                            run_manager: 'RunManager') -> Dict:
    """Train CNN and extract features for CatBoost"""
    (emb_a_train, emb_b_train), (emb_a_val, emb_b_val), (emb_a_test, emb_b_test) = cnn_data
    
    # Train CNN
    cnn_model = CNNModel()
    cnn_model.fit((emb_a_train, emb_b_train), y_train, (emb_a_val, emb_b_val), y_val)
    
    # Extract CNN features
    device = cnn_model.device
    cnn_features_train = extract_cnn_features(cnn_model.model, emb_a_train, emb_b_train, device)
    cnn_features_val = extract_cnn_features(cnn_model.model, emb_a_val, emb_b_val, device)
    cnn_features_test = extract_cnn_features(cnn_model.model, emb_a_test, emb_b_test, device)
    
    # Combine features
    X_combined_train = build_combined_features(cnn_features_train, X_train)
    X_combined_val = build_combined_features(cnn_features_val, X_val)
    X_combined_test = build_combined_features(cnn_features_test, X_test)
    
    # Train CatBoost
    catboost_cnn = CatBoostWithCNNFeatures(label_counts_all)
    catboost_cnn.fit(X_combined_train, y_train, X_combined_val, y_val)
    results = catboost_cnn.get_metrics(X_combined_test, y_test)
    run_manager.save_model(catboost_cnn.model, "catboost_cnn_features")
    
    return {"catboost_cnn_features": results, "cnn_model": cnn_model}

