"""
CNN training utilities
"""
from .cnn_training import train_cnn_epoch, predict_cnn_batch
from .cnn_2nx512_training import train_2nx512_epoch, predict_2nx512_batch

__all__ = [
    'train_cnn_epoch',
    'predict_cnn_batch',
    'train_2nx512_epoch',
    'predict_2nx512_batch',
]

