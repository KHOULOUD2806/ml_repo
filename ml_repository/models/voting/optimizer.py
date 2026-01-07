"""
Voting ensemble weight optimization
"""
from typing import List
import numpy as np
from scipy.optimize import minimize


def optimize_ensemble_weights(models: List, X_val, y_val):
    """Optimize weights for ensemble voting"""
    # Get predictions from all models
    predictions = []
    for model in models:
        if hasattr(model, 'predict_proba'):
            proba = model.predict_proba(X_val)
            predictions.append(proba)
    
    predictions = np.array(predictions)
    
    # Objective function: minimize negative accuracy
    def objective(weights):
        weighted_pred = np.average(predictions, axis=0, weights=weights)
        y_pred = np.argmax(weighted_pred, axis=1)
        accuracy = np.mean(y_pred == y_val)
        return -accuracy
    
    # Constraints: weights sum to 1, all positive
    constraints = {'type': 'eq', 'fun': lambda w: np.sum(w) - 1}
    bounds = [(0, 1) for _ in range(len(models))]
    
    # Initial weights (equal)
    initial_weights = np.ones(len(models)) / len(models)
    
    # Optimize
    result = minimize(objective, initial_weights, method='SLSQP',
                     bounds=bounds, constraints=constraints)
    
    return result.x if result.success else initial_weights

