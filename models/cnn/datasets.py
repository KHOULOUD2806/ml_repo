"""
CNN dataset classes
"""
from torch.utils.data import Dataset
import torch
import numpy as np


class CNNDataset(Dataset):
    """Dataset for CNN training"""
    def __init__(self, embeddings_a, embeddings_b, y):
        self.embeddings_a = embeddings_a
        self.embeddings_b = embeddings_b
        self.y = y
    
    def __len__(self):
        return len(self.y)
    
    def __getitem__(self, idx):
        return {
            'listing_a_images': self.embeddings_a[idx],
            'listing_b_images': self.embeddings_b[idx],
            'label': self.y[idx]
        }


class CNNDataset2Nx512(Dataset):
    """Dataset for 2xNx512 CNN"""
    def __init__(self, clip_embeddings, metadata, similarities, y):
        self.clip_embeddings = clip_embeddings
        self.metadata = torch.FloatTensor(metadata)
        self.similarities = torch.FloatTensor(similarities)
        self.y = torch.LongTensor(y)
    
    def __len__(self):
        return len(self.y)
    
    def __getitem__(self, idx):
        return {
            'clip_embeddings': self.clip_embeddings[idx],
            'metadata': self.metadata[idx],
            'similarity': self.similarities[idx],
            'label': self.y[idx]
        }

