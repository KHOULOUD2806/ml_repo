"""
CNN model helper functions
"""
import torch
from torch.utils.data import DataLoader
import numpy as np
from models.cnn.datasets import CNNDataset, CNNDataset2Nx512
from features.cnn.cnn_pair_extractor import CNNPairFeatureExtractor
from features.cnn.cnn_2nx512_architecture import PairClassifier2Nx512


def create_cnn_model(device: str):
    """Create and initialize CNN model"""
    return CNNPairFeatureExtractor(clip_dim=512, use_classifier=True).to(device)


def create_cnn_2nx512_model(metadata_dim: int, max_images: int, device: str):
    """Create and initialize CNN 2Nx512 model"""
    return PairClassifier2Nx512(
        metadata_dim=metadata_dim, max_images=max_images,
        clip_dim=512, num_classes=3
    ).to(device)


def create_cnn_dataloader(embeddings_a, embeddings_b, y, batch_size=32, shuffle=True):
    """Create CNN dataloader"""
    dataset = CNNDataset(embeddings_a, embeddings_b, y)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


def create_cnn_2nx512_dataloader(clip_emb, metadata, similarities, y, batch_size=32, shuffle=True):
    """Create CNN 2Nx512 dataloader"""
    dataset = CNNDataset2Nx512(clip_emb, metadata, similarities, y)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)

