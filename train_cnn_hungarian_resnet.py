#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CNN Training with Hungarian Matching + ResNet-like Architecture
Architecture based on ResNet with residual blocks to process matched pairs
"""

import os
import sys
import json
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.preprocessing import StandardScaler
from collections import Counter
import time

# PyTorch optimizations
torch.backends.cudnn.benchmark = True  # Optimize convolutions for fixed sizes
torch.backends.cudnn.deterministic = False  # Faster (non-deterministic)

# Mixed precision training for faster training
try:
    from torch.amp import autocast, GradScaler
    AMP_AVAILABLE = True
except ImportError:
    # Fallback for older PyTorch versions
    from torch.cuda.amp import autocast, GradScaler
    AMP_AVAILABLE = True

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"🔧 Device: {device}")
if device.type == 'cuda':
    print(f"✅ Mixed Precision Training enabled (FP16)")

# ============================================================================
# Focal Loss for Imbalanced Classes
# ============================================================================

class FocalLoss(nn.Module):
    """
    Focal Loss for addressing class imbalance.
    
    FL(p_t) = -alpha * (1 - p_t)^gamma * log(p_t)
    
    Where:
    - alpha: class weighting factor (equivalent to class_weight)
    - gamma: focusing parameter (default: 2.0)
    - p_t: predicted probability for true class
    
    Higher gamma focuses more on hard examples.
    """
    def __init__(self, alpha=None, gamma=2.0, reduction='mean'):
        """
        Args:
            alpha: Weighting factor for each class (tensor of size num_classes)
                   If None, uses uniform weighting
            gamma: Focusing parameter (default: 2.0)
                   Higher gamma = more focus on hard examples
            reduction: 'mean' or 'sum'
        """
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
    
    def forward(self, inputs, targets):
        """
        Args:
            inputs: (B, num_classes) - logits from model
            targets: (B,) - class indices
        """
        ce_loss = F.cross_entropy(inputs, targets, reduction='none', weight=self.alpha)
        pt = torch.exp(-ce_loss)  # Probability of true class
        focal_loss = ((1 - pt) ** self.gamma) * ce_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss

# ============================================================================
# ResNet Blocks
# ============================================================================

class ResidualBlock(nn.Module):
    """
    Residual block with Bottleneck architecture (like ResNet-50)
    Exact architecture according to ARCHITECTURE_CNN_CONVOLUTIONAL.md:
    - Conv1: 1×1 (reduction)
    - Conv2: 3×3 (detection)
    - Conv3: 1×1 (expansion)
    - Shortcut connection
    """
    def __init__(self, in_channels, out_channels, stride=1):
        super(ResidualBlock, self).__init__()
        
        # Bottleneck architecture: reduction → detection → expansion
        # Conv1: 1×1 (dimension reduction)
        self.conv1 = nn.Conv2d(in_channels, out_channels // 4, kernel_size=1, stride=stride, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels // 4)
        
        # Conv2: 3×3 (pattern detection)
        self.conv2 = nn.Conv2d(out_channels // 4, out_channels // 4, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels // 4)
        
        # Conv3: 1×1 (dimension expansion)
        self.conv3 = nn.Conv2d(out_channels // 4, out_channels, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(out_channels)
        
        # Shortcut connection
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )
        else:
            self.shortcut = nn.Identity()
    
    def forward(self, x):
        identity = self.shortcut(x)
        
        # Bottleneck path
        out = F.relu(self.bn1(self.conv1(x)))
        out = F.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        
        # Residual connection
        out += identity
        out = F.relu(out)
        return out

class ResNetFeatureExtractor(nn.Module):
    """
    ResNet architecture respecting exactly the proposed structure:
    
    Image (224×224×3)
    ↓Conv1: 7×7 → (112×112×64)
    ↓MaxPool → (56×56×64)
    ↓Residual Block 1 (3×) → (56×56×256)
    ↓Residual Block 2 (4×) → (28×28×512)
    ↓Residual Block 3 (6×) → (14×14×1024)
    ↓Residual Block 4 (3×) → (7×7×2048)
    ↓Global Average Pooling → (2048,)
    ↓Projection → (512,)
    
    Adapted for CLIP embeddings (512D) by creating a 2D representation:
    - Each pair (2 embeddings × 512) is transformed into a 2D "image"
    - We create a 2D grid from embeddings to respect the architecture
    """
    def __init__(self, n_pairs=20, clip_dim=512):
        super(ResNetFeatureExtractor, self).__init__()
        
        self.n_pairs = n_pairs
        self.clip_dim = clip_dim
        
        # Create a 2D representation to respect exactly the ResNet architecture
        # Target architecture: 224×224×3 → Conv1 stride=2 → 112×112×64 → MaxPool stride=2 → 56×56×64
        # For CLIP embeddings, we create a 224×224×1 representation to respect exact dimensions
        # 224×224 = 50176 pixels (acceptable with optimizations)
        self.input_projection_large = nn.Sequential(
            # Progressive projection: 1024 → 2048 → 224*224 to respect exact architecture
            nn.Linear(2 * clip_dim, 2048),  # 2*512 = 1024 → 2048
            nn.BatchNorm1d(2048),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(2048, 224 * 224),  # 2048 → 224*224 = 50176 (exact architecture)
            nn.BatchNorm1d(224 * 224),
            nn.ReLU()
        )
        
        # Conv1: 7×7, stride=2 → (112×112×64) as in exact architecture
        # To obtain (112×112) from a larger representation, we adapt
        # If input is 224×224 → stride=2 → (112×112)
        # If input is 64×64 → use stride=1 then MaxPool stride=2 to obtain (56×56)
        # To respect exactly the architecture, we create a 224×224 representation
        self.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        # Output after Conv1 stride=2: (B*n_pairs, 64, H/2, W/2)
        
        # MaxPool: 3×3, stride=2 → (56×56×64) as in exact architecture
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        # Output: (B*n_pairs, 64, 56, 56)
        
        # Residual Blocks according to exact proposed architecture
        # Block 1: 3× blocks → 256 channels, stride=1 → (56×56×256)
        self.layer1 = self._make_layer(64, 256, 3, stride=1)
        # Block 2: 4× blocks → 512 channels, stride=2 → (28×28×512)
        self.layer2 = self._make_layer(256, 512, 4, stride=2)
        # Block 3: 6× blocks → 1024 channels, stride=2 → (14×14×1024)
        self.layer3 = self._make_layer(512, 1024, 6, stride=2)
        # Block 4: 3× blocks → 2048 channels, stride=2 → (7×7×2048)
        self.layer4 = self._make_layer(1024, 2048, 3, stride=2)
        
        # Global Average Pooling → (2048,) as in proposed architecture
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        
        # Projection: 2048 -> 512 (as in proposed architecture)
        self.projection = nn.Sequential(
            nn.Linear(2048, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.3)
        )
    
    def _make_layer(self, in_channels, out_channels, num_blocks, stride):
        """Create a layer with multiple residual blocks"""
        layers = []
        # First block with stride
        layers.append(ResidualBlock(in_channels, out_channels, stride))
        # Following blocks with stride=1
        for _ in range(1, num_blocks):
            layers.append(ResidualBlock(out_channels, out_channels, stride=1))
        return nn.Sequential(*layers)
    
    def forward(self, x):
        """
        Args:
            x: (B, n_pairs, 2, clip_dim) - pairs matched by Hungarian
        Returns:
            features: (B, 512) - extracted features for each batch
        """
        B, n_pairs, pair_len, clip_dim = x.size()
        
        # Create a 2D representation from embedding pairs
        # Input: (B, n_pairs, 2, 512) → Reshape to (B*n_pairs, 2*512)
        x_reshaped = x.view(B * n_pairs, 2 * clip_dim)  # (B*n_pairs, 1024)
        
        # Projection to 2D representation (224×224) to respect EXACTLY the architecture
        # Target architecture: Image (224×224×3) → Conv1 stride=2 → (112×112×64) → MaxPool stride=2 → (56×56×64)
        x_2d = self.input_projection_large(x_reshaped)  # (B*n_pairs, 224*224)
        x_2d = x_2d.view(B * n_pairs, 1, 224, 224)  # (B*n_pairs, 1, 224, 224)
        
        # Conv1: 7×7, stride=2 → (112×112×64) as in exact architecture
        x = F.relu(self.bn1(self.conv1(x_2d)))  # (B*n_pairs, 64, 112, 112)
        
        # MaxPool: 3×3, stride=2 → (56×56×64) as in exact architecture
        x = self.maxpool(x)  # (B*n_pairs, 64, 56, 56)
        
        # Residual Block 1 (3×) → (56×56×256) as in proposed architecture
        x = self.layer1(x)  # (B*n_pairs, 256, 56, 56)
        
        # Residual Block 2 (4×) → (28×28×512) as in proposed architecture
        x = self.layer2(x)  # (B*n_pairs, 512, 28, 28)
        
        # Residual Block 3 (6×) → (14×14×1024) as in proposed architecture
        x = self.layer3(x)  # (B*n_pairs, 1024, 14, 14)
        
        # Residual Block 4 (3×) → (7×7×2048) as in proposed architecture
        x = self.layer4(x)  # (B*n_pairs, 2048, 7, 7)
        
        # Global Average Pooling → (2048,) as in proposed architecture
        x = self.avgpool(x)  # (B*n_pairs, 2048, 1, 1)
        x = x.view(B * n_pairs, 2048)  # (B*n_pairs, 2048)
        
        # Projection → (512,) as in proposed architecture
        x = self.projection(x)  # (B*n_pairs, 512)
        
        # Reshape to (B, n_pairs, 512) for improved aggregation
        x = x.view(B, n_pairs, 512)
        
        return x  # Return all pair features for improved aggregation

# ============================================================================
# Improved Aggregation Modules
# ============================================================================

class AttentionAggregation(nn.Module):
    """Attention mechanism to weight pairs by importance"""
    def __init__(self, feature_dim=512):
        super().__init__()
        self.attention = nn.Sequential(
            nn.Linear(feature_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, 1)
        )
    
    def forward(self, pair_features):
        attn_weights = self.attention(pair_features)
        attn_weights = F.softmax(attn_weights, dim=1)
        weighted_features = (pair_features * attn_weights).sum(dim=1)
        return weighted_features, attn_weights.squeeze(-1)

class MultiScaleAggregation(nn.Module):
    """Combine multiple aggregation strategies"""
    def __init__(self, feature_dim=512, top_k=5):
        super().__init__()
        self.top_k = top_k
    
    def forward(self, x):
        max_features = torch.max(x, dim=1)[0]
        mean_features = torch.mean(x, dim=1)
        std_features = torch.std(x, dim=1)
        top_k = min(self.top_k, x.size(1))
        if top_k > 0:
            top_k_values, _ = torch.topk(x, top_k, dim=1)
            top_k_mean = torch.mean(top_k_values, dim=1)
        else:
            top_k_mean = torch.zeros_like(max_features)
        combined = torch.cat([max_features, mean_features, std_features, top_k_mean], dim=-1)
        return combined

class SimilarityFeatureExtractor(nn.Module):
    """Extract similarity-based features from matched pairs"""
    def __init__(self, max_top_k=20):
        super().__init__()
        self.max_top_k = max_top_k  # Maximum top similarities to use
    
    def forward(self, matched_pairs):
        B, n_pairs, pair_len, clip_dim = matched_pairs.shape
        similarity_features_list = []
        for b in range(B):
            batch_sims = []
            for p in range(n_pairs):
                emb_a = matched_pairs[b, p, 0, :]
                emb_b = matched_pairs[b, p, 1, :]
                if torch.any(emb_a != 0) and torch.any(emb_b != 0):
                    emb_a_norm = F.normalize(emb_a, p=2, dim=0)
                    emb_b_norm = F.normalize(emb_b, p=2, dim=0)
                    sim = torch.dot(emb_a_norm, emb_b_norm)
                    batch_sims.append(sim)
            if len(batch_sims) > 0:
                batch_sims = torch.stack(batch_sims)
                # Use directly the top similarities (no mean)
                # Use maximum top similarities available (up to max_top_k)
                top_k = min(self.max_top_k, len(batch_sims))
                if top_k > 0:
                    top_k_values, _ = torch.topk(batch_sims, top_k)
                    # Pad with 0 if fewer than max_top_k pairs
                    top_padded = torch.zeros(self.max_top_k, device=matched_pairs.device)
                    top_padded[:top_k] = top_k_values
                else:
                    top_padded = torch.zeros(self.max_top_k, device=matched_pairs.device)
            else:
                top_padded = torch.zeros(self.max_top_k, device=matched_pairs.device)
            # Features: [top1, top2, ..., topN] where N = max_top_k (no mean)
            similarity_features_list.append(top_padded)
        return torch.stack(similarity_features_list)

class HungarianResNetCNN(nn.Module):
    """
    Improved ResNet CNN with all solutions to better distinguish classes
    Exact ResNet architecture + Attention + Multi-scale + Similarity Features
    """
    def __init__(self,
                 n_pairs: int = 20,
                 pair_len: int = 2,
                 clip_dim: int = 512,
                 engineered_dim: int = 56,
                 num_classes: int = 3,
                 use_attention: bool = True,
                 use_multiscale: bool = True,
                 use_similarity_features: bool = True):
        super().__init__()
        
        self.n_pairs = n_pairs
        self.pair_len = pair_len
        self.clip_dim = clip_dim
        self.engineered_dim = engineered_dim
        self.use_attention = use_attention
        self.use_multiscale = use_multiscale
        self.use_similarity_features = use_similarity_features
        
        # ResNet Feature Extractor (returns all pair features)
        self.resnet_extractor = ResNetFeatureExtractor(
            n_pairs=n_pairs,
            clip_dim=clip_dim
        )
        
        # Attention aggregation
        if use_attention:
            self.attention = AttentionAggregation(feature_dim=512)
        
        # Multi-scale aggregation
        if use_multiscale:
            self.multiscale = MultiScaleAggregation(feature_dim=512, top_k=5)
            resnet_output_dim = 512 * 4  # 2048
        else:
            resnet_output_dim = 512
        
        # Similarity feature extractor
        if use_similarity_features:
            self.similarity_extractor = SimilarityFeatureExtractor(max_top_k=n_pairs)
            similarity_dim = n_pairs  # topN individual only (N = n_pairs), no mean/max/min/std
        else:
            similarity_dim = 0
        
        # Enhanced metadata encoder with increased regularization
        self.metadata_encoder = nn.Sequential(
            nn.Linear(engineered_dim, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.3),  # Increased from 0.2
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.2),  # Increased from 0.1
            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.ReLU()
        )
        
        # Combined features dimension
        combined_dim = resnet_output_dim + similarity_dim + 32
        
        # Enhanced Classifier MLP with increased regularization to reduce overfitting
        self.classifier = nn.Sequential(
            nn.Linear(combined_dim, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.6),  # Increased from 0.5
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.4),  # Increased from 0.3
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.3),  # Increased from 0.2
            nn.Linear(128, num_classes)
        )
    
    def forward(self, pair_clip: torch.Tensor, engineered: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pair_clip: (B, n_pairs, pair_len=2, clip_dim)
            engineered: (B, engineered_dim)
        Returns:
            output: (B, num_classes)
        """
        # Extract features using ResNet (returns all pair features)
        pair_features = self.resnet_extractor(pair_clip)  # (B, n_pairs, 512)
        
        # Apply attention if enabled
        if self.use_attention:
            weighted_features, attn_weights = self.attention(pair_features)  # (B, 512)
            if self.use_multiscale:
                # Use multiscale on all pair features
                resnet_features = self.multiscale(pair_features)  # (B, 2048)
            else:
                resnet_features = weighted_features  # (B, 512)
        elif self.use_multiscale:
            resnet_features = self.multiscale(pair_features)  # (B, 2048)
        else:
            # Fallback to max pooling
            resnet_features = torch.max(pair_features, dim=1)[0]  # (B, 512)
        
        # Extract similarity features
        if self.use_similarity_features:
            similarity_features = self.similarity_extractor(pair_clip)  # (B, n_pairs)
        else:
            similarity_features = None
        
        # Encode metadata
        metadata_features = self.metadata_encoder(engineered)  # (B, 32)
        
        # Combine all features
        features_list = [resnet_features, metadata_features]
        if similarity_features is not None:
            features_list.append(similarity_features)
        
        combined = torch.cat(features_list, dim=-1)  # (B, combined_dim)
        
        # Classify
        output = self.classifier(combined)
        return output

# ============================================================================
# Dataset (same as train_cnn_hungarian.py)
# ============================================================================

class HungarianPairDataset(Dataset):
    """Dataset for Hungarian matching format (top_k, 2, 512)"""
    
    def __init__(self, matched_pairs_list, metadata, similarities, y, max_pairs=20):
        """
        Args:
            matched_pairs_list: List of lists, each inner list is (top_k, 2, 512)
            metadata: Metadata features
            similarities: Image similarity scores
            y: Labels
            max_pairs: Maximum number of pairs to use (pad or truncate)
        """
        self.max_pairs = max_pairs
        self.clip_dim = 512
        
        # Prepare CLIP embeddings
        self.clip_embeddings = self._prepare_clip_embeddings(matched_pairs_list)
        
        # Metadata and similarity
        self.metadata = torch.FloatTensor(metadata)
        self.similarities = torch.FloatTensor(similarities)
        self.y = torch.LongTensor(y)
    
    def _prepare_clip_embeddings(self, matched_pairs_list):
        """Prepare CLIP embeddings to shape (batch, max_pairs, 2, 512)"""
        batch_clip = []
        
        for pairs in matched_pairs_list:
            # pairs is (top_k, 2, 512) from Hungarian matching
            if isinstance(pairs, list) and len(pairs) > 0:
                pairs_array = np.array(pairs[:self.max_pairs])
                if len(pairs_array) < self.max_pairs:
                    # Pad with zeros
                    padding = np.zeros((self.max_pairs - len(pairs_array), 2, 512), dtype=np.float32)
                    pairs_array = np.vstack([pairs_array, padding])
            else:
                pairs_array = np.zeros((self.max_pairs, 2, 512), dtype=np.float32)
            
            batch_clip.append(pairs_array)
        
        return torch.FloatTensor(np.array(batch_clip))  # (batch, max_pairs, 2, 512)
    
    def __len__(self):
        return len(self.y)
    
    def __getitem__(self, idx):
        return {
            'clip_embeddings': self.clip_embeddings[idx],  # (max_pairs, 2, 512)
            'metadata': self.metadata[idx],
            'similarity': self.similarities[idx],
            'label': self.y[idx]
        }

# ============================================================================
# Data Loading (same as train_cnn_hungarian.py)
# ============================================================================

def load_hungarian_features(features_file, max_pairs=20):
    """Load features in Hungarian matching format"""
    with open(features_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    features = data.get('features', [])
    
    matched_pairs_list = []
    metadata_list = []
    similarities = []
    y = []
    
    exclude_keys = {
        'pair_id', 'listing_a_id', 'listing_b_id', 'label', 'label_numeric',
        'matched_pairs', 'num_pairs', 'embeddings_a', 'embeddings_b',
        'num_images_a', 'num_images_b', 'image_similarity'
    }
    
    # First pass: collect all metadata keys to ensure consistent dimensions
    all_metadata_keys = set()
    for feat in features:
        for key in feat.keys():
            if key not in exclude_keys:
                all_metadata_keys.add(key)
    all_metadata_keys = sorted(all_metadata_keys)
    
    print(f"[INFO] Found {len(all_metadata_keys)} metadata features")
    
    # Sort features by listing IDs (listing_a_id, then listing_b_id) for consistent ordering
    print("[INFO] Sorting features by listing IDs...")
    features_sorted = sorted(
        features,
        key=lambda x: (
            x.get('listing_a_id', ''),
            x.get('listing_b_id', '')
        )
    )
    print(f"[OK] Features sorted by listing (listing_a_id, listing_b_id)")
    print()
    
    for feat in features_sorted:
        if feat.get('label_numeric') is None:
            continue
        
        # Get matched pairs from Hungarian algorithm
        matched_pairs = feat.get('matched_pairs', [])
        if not matched_pairs:
            continue
        
        matched_pairs_list.append(matched_pairs)
        
        # Similarity
        similarity = feat.get('image_similarity', 0.0)
        similarities.append(similarity)
        
        # Metadata features - use consistent key order
        metadata_feat = []
        for key in all_metadata_keys:
            value = feat.get(key)
            if isinstance(value, (int, float)):
                metadata_feat.append(float(value))
            elif isinstance(value, bool):
                metadata_feat.append(1.0 if value else 0.0)
            elif value is None:
                metadata_feat.append(0.0)
            elif isinstance(value, (list, dict, str)):
                # Skip non-numeric types
                metadata_feat.append(0.0)
            else:
                metadata_feat.append(0.0)
        
        metadata_list.append(metadata_feat)
        y.append(feat['label_numeric'])
    
    metadata_array = np.array(metadata_list)
    
    # If no metadata features, create a dummy one
    if metadata_array.shape[1] == 0:
        print("[WARNING] No metadata features found, using dummy feature")
        metadata_array = np.zeros((len(metadata_list), 1))
    
    return (matched_pairs_list, 
            metadata_array, 
            np.array(similarities), 
            np.array(y))

# ============================================================================
# Training Functions
# ============================================================================

def train_epoch(model, dataloader, criterion, optimizer, device, scaler=None):
    """Train for one epoch with mixed precision and optimizations"""
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    
    for batch in dataloader:
        # Use non_blocking for asynchronous GPU transfers (faster)
        clip_emb = batch['clip_embeddings'].to(device, non_blocking=True)
        meta = batch['metadata'].to(device, non_blocking=True)
        labels = batch['label'].to(device, non_blocking=True)
        
        optimizer.zero_grad(set_to_none=True)  # Faster than zero_grad()
        
        # Mixed precision training
        if scaler is not None:
            with autocast(device_type='cuda'):
                outputs = model(clip_emb, meta)
                loss = criterion(outputs, labels)
            
            scaler.scale(loss).backward()
            # Gradient clipping
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            # Fallback to FP32 if scaler not available
            outputs = model(clip_emb, meta)
            loss = criterion(outputs, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
        
        total_loss += loss.item()
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
    
    return total_loss / len(dataloader), 100 * correct / total

def evaluate(model, dataloader, criterion, device, scaler=None):
    """Evaluate model with mixed precision and optimizations"""
    model.eval()
    total_loss = 0
    correct = 0
    total = 0
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for batch in dataloader:
            # Use non_blocking for asynchronous GPU transfers
            clip_emb = batch['clip_embeddings'].to(device, non_blocking=True)
            meta = batch['metadata'].to(device, non_blocking=True)
            labels = batch['label'].to(device, non_blocking=True)
            
            # Mixed precision for evaluation (faster)
            if scaler is not None:
                with autocast(device_type='cuda'):
                    outputs = model(clip_emb, meta)
                    loss = criterion(outputs, labels)
            else:
                outputs = model(clip_emb, meta)
                loss = criterion(outputs, labels)
            
            total_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    return total_loss / len(dataloader), 100 * correct / total, all_preds, all_labels

# ============================================================================
# Main
# ============================================================================

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("features_file", help="Features file with Hungarian matching (features_clip_hungarian_matched.json)")
    parser.add_argument("--max-pairs", type=int, default=20, help="Max pairs per listing (default: 20)")
    parser.add_argument("--test-size", type=float, default=0.2, help="Test set size")
    parser.add_argument("--batch-size", type=int, default=4, help="Batch size (default: 4, reduced for GPU memory)")
    parser.add_argument("--epochs", type=int, default=100, help="Number of epochs")
    parser.add_argument("--lr", type=float, default=2e-4, help="Learning rate")
    parser.add_argument("--random-state", type=int, default=42, help="Random state")
    parser.add_argument("--model-output", default="best_cnn_hungarian_resnet_model.pth", help="Model output file")
    args = parser.parse_args()
    
    print("=" * 80)
    print("CNN TRAINING - HUNGARIAN MATCHING + RESNET ARCHITECTURE")
    print("=" * 80)
    print(f"📊 Input: {args.features_file}")
    print(f"📊 Max pairs: {args.max_pairs}")
    print(f"📝 Batch size: {args.batch_size}")
    print(f"📝 Epochs: {args.epochs}")
    print()
    
    # Load features
    print("[INFO] Loading features...")
    matched_pairs_list, metadata, similarities, y = load_hungarian_features(
        args.features_file, max_pairs=args.max_pairs
    )
    
    print(f"[OK] {len(y)} samples prepared")
    print(f"   Metadata dim: {metadata.shape[1]}")
    print()
    
    # Check label distribution
    labels_count = Counter(y)
    print("📊 Label distribution:")
    label_names = {0: 'duplicate', 1: 'same_house', 2: 'none'}
    for label_num, count in sorted(labels_count.items()):
        label_name = label_names.get(label_num, f'label_{label_num}')
        print(f"   {label_name} ({label_num}): {count}")
    print()
    
    # Split train/test
    print("[INFO] Train/test split...")
    indices = np.arange(len(y))
    train_idx, test_idx = train_test_split(
        indices, test_size=args.test_size, random_state=args.random_state, stratify=y
    )
    
    train_pairs = [matched_pairs_list[i] for i in train_idx]
    test_pairs = [matched_pairs_list[i] for i in test_idx]
    
    # Normalize metadata
    scaler = StandardScaler()
    metadata_train = scaler.fit_transform(metadata[train_idx])
    metadata_test = scaler.transform(metadata[test_idx])
    
    # Create datasets
    train_dataset = HungarianPairDataset(
        train_pairs, metadata_train, similarities[train_idx], y[train_idx], max_pairs=args.max_pairs
    )
    test_dataset = HungarianPairDataset(
        test_pairs, metadata_test, similarities[test_idx], y[test_idx], max_pairs=args.max_pairs
    )
    
    # DataLoader optimizations to speed up (reduced to save memory)
    num_workers = min(2, os.cpu_count() or 1)  # Reduced from 8 to 2 to save memory
    pin_memory = device.type == 'cuda'  # Pin memory for faster GPU transfer
    
    train_loader = DataLoader(
        train_dataset, 
        batch_size=args.batch_size, 
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=False,  # Disabled to save memory
        prefetch_factor=1 if num_workers > 0 else 1  # Reduced from 2 to 1
    )
    test_loader = DataLoader(
        test_dataset, 
        batch_size=args.batch_size, 
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=False,
        prefetch_factor=1 if num_workers > 0 else 1
    )
    
    print(f"[OK] Train: {len(train_dataset)}, Test: {len(test_dataset)}")
    print()
    
    # Model - ResNet architecture
    print("[INFO] Creating ResNet model with ALL improvements...")
    print("   ✅ Attention mechanism: Enabled")
    print("   ✅ Multi-scale aggregation: Enabled")
    print("   ✅ Similarity features: Enabled")
    print("   ✅ Enhanced metadata encoding: Enabled")
    print()
    
    model = HungarianResNetCNN(
        n_pairs=args.max_pairs,
        pair_len=2,
        clip_dim=512,
        engineered_dim=metadata.shape[1],
        num_classes=3,
        use_attention=True,
        use_multiscale=True,
        use_similarity_features=True
    ).to(device)
    
    # Optimization: Compile model to speed up (PyTorch 2.0+)
    # DISABLED by default to save GPU memory
    # Uncomment if you have enough GPU memory
    # try:
    #     if hasattr(torch, 'compile'):
    #         print("[INFO] Compiling model for faster training (torch.compile)...")
    #         model = torch.compile(model, mode='reduce-overhead')
    #         print("✅ Model compiled successfully")
    # except Exception as e:
    #     print(f"[WARNING] Could not compile model: {e}")
    #     print("   Continuing without compilation...")
    print("[INFO] Model compilation disabled to save GPU memory")
    print()
    
    print(model)
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total trainable parameters: {trainable_params:,}")
    print()
    
    # Loss and optimizer - Using Focal Loss for better handling of imbalanced classes
    from sklearn.utils.class_weight import compute_class_weight
    class_weights_balanced = compute_class_weight(
        'balanced',
        classes=np.unique(y),
        y=y
    )
    class_weights_dict = dict(zip(np.unique(y), class_weights_balanced))
    
    # Apply STRONG boost to same_house (very rare class, recall=0% currently)
    original_same_house_weight = class_weights_dict[1]
    boosted_same_house = min(original_same_house_weight * 5.0, 15.0)  # Aggressive boost
    class_weights_dict[1] = boosted_same_house
    print(f"⚠️  same_house weight strongly increased: {original_same_house_weight:.2f} → {boosted_same_house:.2f}")
    
    # Moderate boost for none
    original_none_weight = class_weights_dict[2]
    class_weights_dict[2] = min(original_none_weight * 1.15, 1.8)
    
    weights_tensor = torch.FloatTensor([class_weights_dict[i] for i in range(3)]).to(device)
    
    # Use Focal Loss instead of CrossEntropyLoss for better handling of imbalanced classes
    # gamma=2.0 focuses more on hard examples, alpha provides class weighting
    criterion = FocalLoss(alpha=weights_tensor, gamma=2.0, reduction='mean')
    print(f"✅ Using Focal Loss (gamma=2.0) for better handling of imbalanced classes")
    print(f"   Class weights (alpha): {class_weights_dict}")
    print()
    
    # Optimizer with optimized parameters and increased weight decay for regularization
    optimizer = optim.AdamW(
        model.parameters(), 
        lr=args.lr, 
        weight_decay=2e-4,  # Increased from 1e-4 to reduce overfitting
        betas=(0.9, 0.999),  # Default but explicit
        eps=1e-8,
        amsgrad=False  # No need for AMSGrad in this case
    )
    
    # Optimized scheduler with optional warmup
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, 
        mode='min', 
        factor=0.5, 
        patience=10, 
        min_lr=1e-6,
        verbose=True  # Display LR changes
    )
    # Additional GPU optimizations
    if device.type == 'cuda':
        torch.backends.cudnn.benchmark = True  # Optimize convolutions
        torch.backends.cudnn.deterministic = False  # Faster (non-deterministic)
        # Optimize GPU memory
        torch.cuda.empty_cache()
    
    print(f"   Learning rate: {args.lr}")
    print(f"   DataLoader workers: {num_workers}")
    print(f"   Pin memory: {pin_memory}")
    print(f"   Prefetch factor: 1")
    print(f"   CuDNN benchmark: {torch.backends.cudnn.benchmark}")
    print()
    
    # Mixed precision scaler
    scaler = None
    if device.type == 'cuda':
        # Clear GPU memory before starting
        torch.cuda.empty_cache()
        import gc
        gc.collect()
        
        try:
            scaler = GradScaler('cuda')
        except TypeError:
            # Fallback for older PyTorch versions
            scaler = GradScaler()
        print("✅ Mixed Precision Training (FP16) enabled to speed up training")
    print()
    
    # Training
    print("=" * 80)
    print("TRAINING")
    print("=" * 80)
    
    best_test_acc = 0
    best_test_loss = float('inf')
    best_epoch = 0
    patience_counter = 0
    early_stop_patience = 10  # Early stopping after 10 epochs without improvement
    
    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device, scaler)
        test_loss, test_acc, _, _ = evaluate(model, test_loader, criterion, device, scaler)
        
        scheduler.step(test_loss)
        
        # Early stopping
        improved = False
        if test_acc > best_test_acc:
            improved = True
        elif test_acc == best_test_acc and test_loss < best_test_loss:
            improved = True
        
        if improved:
            best_test_loss = test_loss
            best_test_acc = test_acc
            best_epoch = epoch
            patience_counter = 0
            torch.save(model.state_dict(), args.model_output)
        else:
            patience_counter += 1
        
        # Display progress every epoch
        status = "✅ NEW BEST" if improved else f"⏳ (patience: {patience_counter}/{early_stop_patience})"
        print(f"Epoch {epoch}/{args.epochs} {status}")
        print(f"  Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%")
        print(f"  Test Loss: {test_loss:.4f}, Test Acc: {test_acc:.2f}%")
        if improved:
            print(f"  💾 Model saved (best test loss: {test_loss:.4f}, best acc: {test_acc:.2f}%)")
        print()
        
        # Early stopping
        if patience_counter >= early_stop_patience:
            print(f"⏹️  Early stopping at epoch {epoch} (no improvement for {early_stop_patience} epochs)")
            print(f"   Best model was at epoch {best_epoch} with test loss: {best_test_loss:.4f}")
            break
    
    # Load best model
    print("[INFO] Loading best model...")
    model.load_state_dict(torch.load(args.model_output))
    
    # Final evaluation
    print("=" * 80)
    print("FINAL EVALUATION")
    print("=" * 80)
    print()
    
    _, final_acc, y_pred, y_true = evaluate(model, test_loader, criterion, device)
    
    print(f"📊 Test Accuracy: {final_acc:.2f}%")
    print()
    print("📊 Classification Report:")
    print(classification_report(y_true, y_pred, target_names=['duplicate', 'same_house', 'none'], zero_division=0))
    print()
    print("📊 Confusion Matrix:")
    cm = confusion_matrix(y_true, y_pred)
    print("      Pred:  duplicate  same_house  none")
    for i, label in enumerate(['duplicate', 'same_house', 'none']):
        print(f"True {label:10s}: {cm[i]}")
    print()
    print(f"✅ Best model at epoch {best_epoch}: Accuracy={best_test_acc:.2f}%, Loss={best_test_loss:.4f}")
    print(f"✅ Model saved: {args.model_output}")

if __name__ == "__main__":
    main()
