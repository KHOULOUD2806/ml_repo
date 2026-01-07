"""
CatBoost hyperparameters configuration
"""
from catboost import CatBoostClassifier


def get_catboost_params() -> dict:
    """Get CatBoost hyperparameters as dict"""
    from pathlib import Path
    artifacts_dir = Path("artifacts")
    artifacts_dir.mkdir(exist_ok=True)
    catboost_info_dir = artifacts_dir / "catboost_info"
    
    return {
        'iterations': 2000,
        'learning_rate': 0.03,
        'depth': 10,
        'loss_function': 'MultiClass',
        'eval_metric': 'MultiClass',
        'random_seed': 42,
        'verbose': False,
        'early_stopping_rounds': 100,
        'l2_leaf_reg': 3,
        'border_count': 128,
        'bagging_temperature': 0.5,
        'random_strength': 1.0,
        'max_leaves': 64,
        'grow_policy': 'Lossguide',
        'train_dir': str(catboost_info_dir)  # CatBoost training artifacts directory
    }


def create_catboost_model(class_weights: dict) -> CatBoostClassifier:
    """Create CatBoost model with best hyperparameters"""
    params = get_catboost_params()
    params['class_weights'] = class_weights
    return CatBoostClassifier(**params)

