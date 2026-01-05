"""
Voting ensemble model - combines multiple models for better predictions
"""
from .voting_ensemble import VotingEnsembleModel
from .optimizer import optimize_ensemble_weights

__all__ = [
    'VotingEnsembleModel',
    'optimize_ensemble_weights',
]
