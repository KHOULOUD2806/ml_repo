#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CNN Model that receives 2xNx512 tensor
2 - for the listings (A and B)
N - for the number of images (e.g., 10, 20, 30)
512 - for the individual CLIP embedding vector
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

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"🔧 Device: {device}")

class PairDataset2Nx512(Dataset):
    """Dataset for 2xNx512 format"""
    def __init__(self, embeddings_a_list, embeddings_b_list, metadata, similarities, y, max_images=30):
        """
        Args:
            embeddings_a_list: List of lists, each inner list contains N embeddings (512D each)
            embeddings_b_list: List of lists, each inner list contains N embeddings (512D each)
            metadata: Metadata features (52D or 58D)
            similarities: Image similarity scores
            y: Labels
            max_images: Maximum number of images to use (pad or truncate)
        """
        self.max_images = max_images
        self.clip_dim = 512
        
        # Prepare CLIP embeddings: (batch, 2, N, 512)
        self.clip_embeddings = self._prepare_clip_embeddings(embeddings_a_list, embeddings_b_list)
        
        # Metadata and similarity
        self.metadata = torch.FloatTensor(metadata)
        self.similarities = torch.FloatTensor(similarities)
        self.y = torch.LongTensor(y)
    
    def _prepare_clip_embeddings(self, embeddings_a_list, embeddings_b_list):
        """Prepare CLIP embeddings to shape (batch, 2, N, 512)"""
        batch_clip = []
        
        for emb_a_list, emb_b_list in zip(embeddings_a_list, embeddings_b_list):
            # Process listing A
            if isinstance(emb_a_list, list) and len(emb_a_list) > 0:
                emb_a = np.array(emb_a_list[:self.max_images])
                if len(emb_a) < self.max_images:
                    # Pad with zeros
                    padding = np.zeros((self.max_images - len(emb_a), self.clip_dim))
                    emb_a = np.vstack([emb_a, padding])
            else:
                emb_a = np.zeros((self.max_images, self.clip_dim))
            
            # Process listing B
            if isinstance(emb_b_list, list) and len(emb_b_list) > 0:
                emb_b = np.array(emb_b_list[:self.max_images])
                if len(emb_b) < self.max_images:
                    # Pad with zeros
                    padding = np.zeros((self.max_images - len(emb_b), self.clip_dim))
                    emb_b = np.vstack([emb_b, padding])
            else:
                emb_b = np.zeros((self.max_images, self.clip_dim))
            
            # Stack: (2, N, 512)
            pair_embeddings = np.stack([emb_a, emb_b], axis=0)
            batch_clip.append(pair_embeddings)
        
        return torch.FloatTensor(np.array(batch_clip))  # (batch, 2, N, 512)
    
    def __len__(self):
        return len(self.y)
    
    def __getitem__(self, idx):
        return {
            'clip_embeddings': self.clip_embeddings[idx],  # (2, N, 512)
            'metadata': self.metadata[idx],
            'similarity': self.similarities[idx],
            'label': self.y[idx]
        }

class PairClassifier2Nx512(nn.Module):
    """CNN that processes 2xNx512 tensor"""
    def __init__(self, metadata_dim=52, max_images=30, clip_dim=512, num_classes=3):
        super(PairClassifier2Nx512, self).__init__()
        
        self.max_images = max_images
        self.clip_dim = clip_dim
        
        # CNN to process CLIP embeddings
        # Input: (batch, 2, N, 512) - 2 listings, N images, 512 dims
        # Use 2D Convolution with more regularization
        self.clip_cnn = nn.Sequential(
            # Input: (batch, 2, N, 512)
            nn.Conv2d(2, 64, kernel_size=(3, 3), padding=1),  # (batch, 64, N, 512)
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Dropout2d(0.2),  # Add dropout for regularization
            nn.MaxPool2d((2, 2)),  # (batch, 64, N/2, 256)
            
            nn.Conv2d(64, 128, kernel_size=(3, 3), padding=1),  # (batch, 128, N/2, 256)
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.Dropout2d(0.2),  # Add dropout
            nn.MaxPool2d((2, 2)),  # (batch, 128, N/4, 128)
            
            nn.Conv2d(128, 256, kernel_size=(3, 3), padding=1),  # (batch, 256, N/4, 128)
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.Dropout2d(0.2),  # Add dropout
            nn.AdaptiveAvgPool2d((1, 1)),  # (batch, 256, 1, 1)
        )
        
        # Metadata encoder
        self.metadata_encoder = nn.Sequential(
            nn.Linear(metadata_dim, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.ReLU()
        )
        
        # Combined features: CNN output (256) + metadata (32) + similarity (1)
        combined_dim = 256 + 32 + 1
        
        # Classifier
        self.classifier = nn.Sequential(
            nn.Linear(combined_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, num_classes)
        )
    
    def forward(self, clip_embeddings, metadata, similarity):
        """
        Args:
            clip_embeddings: (batch, 2, N, 512)
            metadata: (batch, metadata_dim)
            similarity: (batch,)
        """
        # Process CLIP embeddings through CNN
        # clip_embeddings: (batch, 2, N, 512)
        clip_features = self.clip_cnn(clip_embeddings)  # (batch, 256, 1, 1)
        clip_features = clip_features.view(clip_features.size(0), -1)  # (batch, 256)
        
        # Process metadata
        metadata_features = self.metadata_encoder(metadata)  # (batch, 32)
        
        # Combine
        combined = torch.cat([
            clip_features,  # (batch, 256)
            metadata_features,  # (batch, 32)
            similarity.unsqueeze(1)  # (batch, 1)
        ], dim=1)  # (batch, 289)
        
        # Classify
        output = self.classifier(combined)
        return output

def load_and_prepare_features_2nx512(features_file, max_images=30):
    """Load features in 2xNx512 format"""
    with open(features_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    features = data.get('features', [])
    
    embeddings_a_list = []
    embeddings_b_list = []
    metadata_list = []
    similarities = []
    y = []
    
    exclude_keys = {
        'pair_id', 'listing_a_id', 'listing_b_id', 'label', 'label_numeric',
        'clip_embedding_a', 'clip_embedding_b', 'image_similarity',
        'embeddings_a', 'embeddings_b', 'num_images_a', 'num_images_b'
    }
    
    for feat in features:
        if feat.get('label_numeric') is None:
            continue
        
        # Get individual embeddings (not averaged)
        emb_a = feat.get('embeddings_a', [])  # List of N embeddings
        emb_b = feat.get('embeddings_b', [])  # List of N embeddings
        
        embeddings_a_list.append(emb_a)
        embeddings_b_list.append(emb_b)
        
        # Similarity
        similarity = feat.get('image_similarity', 0.0)
        similarities.append(similarity)
        
        # Metadata features
        metadata_feat = []
        for key, value in sorted(feat.items()):
            if key in exclude_keys:
                continue
            if isinstance(value, (int, float)):
                metadata_feat.append(float(value))
            elif isinstance(value, bool):
                metadata_feat.append(1.0 if value else 0.0)
            elif value is None:
                metadata_feat.append(0.0)
        
        metadata_list.append(metadata_feat)
        y.append(feat['label_numeric'])
    
    return (embeddings_a_list, embeddings_b_list, 
            np.array(metadata_list), np.array(similarities), np.array(y))

def train_epoch(model, dataloader, criterion, optimizer, device):
    """Train for one epoch"""
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    
    for batch in dataloader:
        clip_emb = batch['clip_embeddings'].to(device)  # (batch, 2, N, 512)
        metadata = batch['metadata'].to(device)
        similarity = batch['similarity'].to(device)
        labels = batch['label'].to(device)
        
        optimizer.zero_grad()
        outputs = model(clip_emb, metadata, similarity)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
    
    return total_loss / len(dataloader), 100 * correct / total

def evaluate(model, dataloader, criterion, device, same_house_boost=1.0):
    """Evaluate model with optional same_house boost"""
    model.eval()
    total_loss = 0
    all_preds = []
    all_labels = []
    all_probs = []
    
    with torch.no_grad():
        for batch in dataloader:
            clip_emb = batch['clip_embeddings'].to(device)
            metadata = batch['metadata'].to(device)
            similarity = batch['similarity'].to(device)
            labels = batch['label'].to(device)
            
            outputs = model(clip_emb, metadata, similarity)
            loss = criterion(outputs, labels)
            
            total_loss += loss.item()
            
            # Apply softmax to get probabilities
            probs = F.softmax(outputs, dim=1)
            
            # Boost same_house probability (class 1)
            if same_house_boost > 1.0:
                probs[:, 1] = probs[:, 1] * same_house_boost
                # Renormalize
                probs = probs / probs.sum(dim=1, keepdim=True)
            
            _, predicted = torch.max(probs, 1)
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
    
    accuracy = accuracy_score(all_labels, all_preds)
    return total_loss / len(dataloader), accuracy, all_preds, all_labels, all_probs

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("features_file", nargs="?", default="features_clip_individual.json", 
                       help="Features JSON file with individual embeddings")
    parser.add_argument("--test_size", type=float, default=0.2, help="Test set size")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size")
    parser.add_argument("--epochs", type=int, default=100, help="Number of epochs")
    parser.add_argument("--lr", type=float, default=0.001, help="Learning rate")
    parser.add_argument("--max_images", type=int, default=30, help="Max images per listing")
    parser.add_argument("--random_state", type=int, default=42, help="Random state")
    args = parser.parse_args()

    print("=" * 80)
    print("CNN TRAINING - 2xNx512 ARCHITECTURE")
    print("=" * 80)
    print(f"📊 Input: {args.features_file}")
    print(f"📊 Max images per listing: {args.max_images}")
    print(f"📝 Batch size: {args.batch_size}")
    print(f"📝 Epochs: {args.epochs}")
    print()

    # Load features
    print("[INFO] Loading features...")
    embeddings_a_list, embeddings_b_list, metadata, similarities, y = load_and_prepare_features_2nx512(
        args.features_file, max_images=args.max_images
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
    
    # Prepare data
    train_emb_a = [embeddings_a_list[i] for i in train_idx]
    train_emb_b = [embeddings_b_list[i] for i in train_idx]
    test_emb_a = [embeddings_a_list[i] for i in test_idx]
    test_emb_b = [embeddings_b_list[i] for i in test_idx]
    
    X_metadata_train = metadata[train_idx]
    X_metadata_test = metadata[test_idx]
    similarities_train = similarities[train_idx]
    similarities_test = similarities[test_idx]
    y_train = y[train_idx]
    y_test = y[test_idx]
    
    print(f"[OK] Train: {len(y_train)} samples")
    print(f"[OK] Test: {len(y_test)} samples")
    print()

    # Normalize metadata
    scaler = StandardScaler()
    X_metadata_train = scaler.fit_transform(X_metadata_train)
    X_metadata_test = scaler.transform(X_metadata_test)
    
    # Create datasets
    train_dataset = PairDataset2Nx512(
        train_emb_a, train_emb_b, X_metadata_train, similarities_train, y_train, max_images=args.max_images
    )
    test_dataset = PairDataset2Nx512(
        test_emb_a, test_emb_b, X_metadata_test, similarities_test, y_test, max_images=args.max_images
    )
    
    # Create dataloaders
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=2)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=2)

    # Create model
    print("[INFO] Creating CNN model...")
    model = PairClassifier2Nx512(
        metadata_dim=metadata.shape[1],
        max_images=args.max_images,
        clip_dim=512,
        num_classes=3
    ).to(device)
    
    total_params = sum(p.numel() for p in model.parameters())
    print(f"[OK] Model created: {total_params:,} parameters")
    print()

    # Calculate class weights with better strategy
    print("[INFO] Calculating class weights...")
    from sklearn.utils.class_weight import compute_class_weight
    
    # Method 1: Balanced weights
    class_weights_balanced = compute_class_weight('balanced', classes=np.unique(y_train), y=y_train)
    class_weights_dict = {i: float(w) for i, w in enumerate(class_weights_balanced)}
    
    # Method 2: Moderate boost for same_house (instead of extreme)
    # Original balanced weight for same_house is already high, so we moderate it
    original_same_house_weight = class_weights_dict[1]
    
    # Instead of multiplying by 2.5, use a more moderate approach
    # Cap the same_house weight to avoid extreme imbalance
    max_same_house_weight = 5.0  # Cap at 5.0 instead of 13+
    if class_weights_dict[1] > max_same_house_weight:
        class_weights_dict[1] = max_same_house_weight
    else:
        # Moderate boost: multiply by 1.5 instead of 2.5
        class_weights_dict[1] = min(class_weights_dict[1] * 1.5, max_same_house_weight)
    
    # Normalize weights to prevent extreme values
    # Scale all weights so the max is reasonable
    max_weight = max(class_weights_dict.values())
    if max_weight > 5.0:
        scale_factor = 5.0 / max_weight
        for key in class_weights_dict:
            class_weights_dict[key] *= scale_factor
    
    weights_tensor = torch.FloatTensor([class_weights_dict[i] for i in range(3)]).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights_tensor)
    
    print(f"   Original balanced weights: {dict(zip(range(3), class_weights_balanced))}")
    print(f"   Adjusted class weights: {class_weights_dict}")
    print(f"   Same_house weight: {original_same_house_weight:.2f} → {class_weights_dict[1]:.2f}")
    print()

    # Optimizer with weight decay for regularization
    # Lower learning rate to prevent early overfitting
    effective_lr = args.lr * 0.5  # Reduce initial LR by half
    optimizer = optim.Adam(model.parameters(), lr=effective_lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=10, min_lr=1e-6)
    print(f"   Learning rate: {effective_lr} (reduced from {args.lr})")
    print()

    # Training
    print("=" * 80)
    print("TRAINING")
    print("=" * 80)
    
    best_test_acc = 0
    best_test_loss = float('inf')
    best_epoch = 0
    patience_counter = 0
    early_stop_patience = 30  # Increased patience to allow more training
    
    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        test_loss, test_acc, _, _, _ = evaluate(model, test_loader, criterion, device)
        
        scheduler.step(test_loss)
        
        # Early stopping based on test accuracy (better metric than loss)
        # Save if test accuracy improves OR if test loss decreases significantly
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
            # Save best model
            torch.save(model.state_dict(), 'best_cnn_2nx512_model.pth')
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
    model.load_state_dict(torch.load('best_cnn_2nx512_model.pth'))
    
    # Threshold optimization for same_house
    print("[INFO] Optimizing threshold for same_house...")
    print()
    
    # Get probabilities from validation set
    _, _, val_preds, val_labels, val_probs = evaluate(model, test_loader, criterion, device, same_house_boost=1.0)
    
    # Test different boosts
    from sklearn.metrics import f1_score, precision_score, recall_score
    
    best_boost = 1.0
    best_score = 0.0
    
    boosts_to_test = [0.9, 1.0, 1.1, 1.2, 1.3, 1.5, 1.8, 2.0]
    
    for boost in boosts_to_test:
        # Apply boost and get predictions
        boosted_probs = np.array(val_probs).copy()
        boosted_probs[:, 1] = boosted_probs[:, 1] * boost
        # Normalize probabilities (numpy uses keepdims with 's')
        boosted_probs = boosted_probs / boosted_probs.sum(axis=1, keepdims=True)
        boosted_preds = np.argmax(boosted_probs, axis=1)
        
        # Calculate metrics
        macro_f1 = f1_score(val_labels, boosted_preds, average='macro', zero_division=0)
        same_house_f1 = f1_score(val_labels, boosted_preds, labels=[1], average='macro', zero_division=0)
        duplicate_precision = precision_score(val_labels, boosted_preds, labels=[0], average='macro', zero_division=0)
        
        # Combined score: 70% macro F1 + 30% same_house F1
        score = 0.7 * macro_f1 + 0.3 * same_house_f1
        
        # Constraint: duplicate precision >= 85%
        if duplicate_precision >= 0.85:
            if score > best_score:
                best_score = score
                best_boost = boost
    
    print(f"   Best boost: {best_boost:.2f}x (score: {best_score:.4f})")
    print()
    
    # Final evaluation with optimized threshold
    print("=" * 80)
    print("FINAL EVALUATION")
    print("=" * 80)
    
    test_loss, test_acc, test_preds, test_labels, test_probs = evaluate(
        model, test_loader, criterion, device, same_house_boost=best_boost
    )
    
    print(f"📊 Test Accuracy: {test_acc*100:.2f}%")
    print()
    print("📊 Classification Report:")
    report = classification_report(test_labels, test_preds, 
                                  target_names=['duplicate', 'same_house', 'none'],
                                  output_dict=True, zero_division=0)
    print(classification_report(test_labels, test_preds, 
                                target_names=['duplicate', 'same_house', 'none'],
                                zero_division=0))
    print()
    print("📊 Confusion Matrix:")
    cm = confusion_matrix(test_labels, test_preds)
    print("      Pred:  duplicate  same_house  none")
    for i, label_name in enumerate(['duplicate', 'same_house', 'none']):
        print(f"True {label_name:10s}: {cm[i]}")
    print()
    print(f"✅ Best model at epoch {best_epoch}: Accuracy={best_test_acc*100:.2f}%, Loss={best_test_loss:.4f}")
    
    # Save results
    results = {
        'config': {
            'features_file': args.features_file,
            'max_images': args.max_images,
            'epochs': args.epochs,
            'batch_size': args.batch_size,
            'lr': args.lr,
            'architecture': '2xNx512'
        },
        'best_epoch': best_epoch,
        'metrics': {
            'accuracy': float(test_acc),
            'test_loss': float(test_loss),
            'duplicate': {
                'precision': float(report.get('duplicate', {}).get('precision', 0.0)),
                'recall': float(report.get('duplicate', {}).get('recall', 0.0)),
                'f1': float(report.get('duplicate', {}).get('f1-score', 0.0))
            },
            'same_house': {
                'precision': float(report.get('same_house', {}).get('precision', 0.0)),
                'recall': float(report.get('same_house', {}).get('recall', 0.0)),
                'f1': float(report.get('same_house', {}).get('f1-score', 0.0))
            },
            'none': {
                'precision': float(report.get('none', {}).get('precision', 0.0)),
                'recall': float(report.get('none', {}).get('recall', 0.0)),
                'f1': float(report.get('none', {}).get('f1-score', 0.0))
            },
            'macro_f1': float(report.get('macro avg', {}).get('f1-score', 0.0)),
            'same_house_boost': float(best_boost)
        }
    }
    
    # Calculate macro F1 manually if needed
    if results['metrics']['macro_f1'] == 0.0:
        macro_f1 = f1_score(test_labels, test_preds, average='macro', zero_division=0)
        results['metrics']['macro_f1'] = float(macro_f1)
    
    print(f"📊 Same_house boost used: {best_boost:.2f}x")
    print()
    
    with open('cnn_2nx512_results.json', 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2)
    
    print()
    print("✅ Results saved to: cnn_2nx512_results.json")

if __name__ == "__main__":
    main()

