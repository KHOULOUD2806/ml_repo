"""
XGBoost model configuration
"""
import xgboost as xgb


def create_xgboost_model():
    """Create XGBoost model with optimized hyperparameters"""
    return xgb.XGBClassifier(
        n_estimators=500, max_depth=8, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, min_child_weight=3,
        gamma=0.1, reg_alpha=0.1, reg_lambda=1.0,
        objective='multi:softprob', num_class=3,
        eval_metric='mlogloss', random_state=42, tree_method='hist'
    )

