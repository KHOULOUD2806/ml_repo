"""
CNN pair feature extractor architecture
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from features.cnn.cnn_encoder import CNNFeatureExtractor
from utils.statics import CLIP_DIM, CNN_FEATURE_DIM


class CNNPairFeatureExtractor(nn.Module):
    """CNN Network that extracts comparison features from two listings"""
    def __init__(self, clip_dim=CLIP_DIM, num_classes=3, use_classifier=True):
        super().__init__()
        self.encoder = CNNFeatureExtractor(clip_dim=clip_dim, num_filters=256, num_layers=4)
        self.comparison = nn.Sequential(
            nn.Linear(CNN_FEATURE_DIM * 5, 512), nn.BatchNorm1d(512), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(512, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(256, CNN_FEATURE_DIM), nn.BatchNorm1d(CNN_FEATURE_DIM), nn.ReLU()
        )
        self.use_classifier = use_classifier
        if use_classifier:
            self.classifier = nn.Sequential(
                nn.Linear(CNN_FEATURE_DIM, 64), nn.BatchNorm1d(64), nn.ReLU(), nn.Dropout(0.2),
                nn.Linear(64, num_classes)
            )
    
    def forward(self, listing_a_images, listing_b_images):
        """Extract comparison features and optionally classify"""
        emb_a = self.encoder(listing_a_images)  # (B, CNN_FEATURE_DIM)
        emb_b = self.encoder(listing_b_images)  # (B, CNN_FEATURE_DIM)
        diff = emb_a - emb_b
        prod = emb_a * emb_b
        abs_diff = torch.abs(diff)
        sum_emb = emb_a + emb_b
        emb_a_norm = F.normalize(emb_a, p=2, dim=1)
        emb_b_norm = F.normalize(emb_b, p=2, dim=1)
        cosine_sim = (emb_a_norm * emb_b_norm).sum(dim=1, keepdim=True)
        cosine_expanded = cosine_sim.expand(-1, CNN_FEATURE_DIM)
        comparison_features = torch.cat([diff, prod, abs_diff, sum_emb, cosine_expanded], dim=1)
        features = self.comparison(comparison_features)  # (B, CNN_FEATURE_DIM)
        if self.use_classifier:
            return self.classifier(features)  # (B, num_classes)
        return features  # (B, CNN_FEATURE_DIM)

