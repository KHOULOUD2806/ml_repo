"""
CNN dataset for feature extraction
"""
from torch.utils.data import Dataset


class CNNDatasetForFeatures(Dataset):
    """Dataset for CNN feature extraction"""
    def __init__(self, embeddings_a, embeddings_b):
        self.embeddings_a = embeddings_a
        self.embeddings_b = embeddings_b
    
    def __len__(self):
        return len(self.embeddings_a)
    
    def __getitem__(self, idx):
        return {
            'listing_a_images': self.embeddings_a[idx],
            'listing_b_images': self.embeddings_b[idx]
        }

