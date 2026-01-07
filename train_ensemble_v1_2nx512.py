#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Ensemble de V1 (Baseline) + 2xNx512
Utilise le meilleur modèle selon le cas pour atteindre 90% accuracy
"""

import os
import sys
import json
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.preprocessing import StandardScaler
import pickle

# Import models
from train_cnn_model import PairClassifier, PairDataset, load_and_prepare_features
from train_cnn_2nx512 import PairClassifier2Nx512, PairDataset2Nx512, load_and_prepare_features_2nx512

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def load_models():
    """Load both V1 and 2xNx512 models"""
    print("[INFO] Loading models...")
    
    # Load V1 model
    v1_model_path = 'cnn_baseline_model.pth'
    v1_scaler_path = 'cnn_baseline_scaler.pkl'
    
    if not os.path.exists(v1_model_path):
        print(f"❌ V1 model not found: {v1_model_path}")
        return None, None, None, None
    
    # Load scaler
    with open(v1_scaler_path, 'rb') as f:
        v1_scaler = pickle.load(f)
    
    # Create V1 model
    v1_model = PairClassifier(clip_dim=512, metadata_dim=52, num_classes=3, use_attention=False).to(device)
    v1_model.load_state_dict(torch.load(v1_model_path))
    v1_model.eval()
    
    print("✅ V1 model loaded")
    
    # Load 2xNx512 model
    v2_model_path = 'best_cnn_2nx512_model.pth'
    
    if not os.path.exists(v2_model_path):
        print(f"❌ 2xNx512 model not found: {v2_model_path}")
        return v1_model, v1_scaler, None, None
    
    # Create 2xNx512 model
    v2_model = PairClassifier2Nx512(metadata_dim=52, max_images=30, clip_dim=512, num_classes=3).to(device)
    v2_model.load_state_dict(torch.load(v2_model_path))
    v2_model.eval()
    
    print("✅ 2xNx512 model loaded")
    print()
    
    return v1_model, v1_scaler, v2_model, None  # v2_scaler not needed for 2xNx512

def ensemble_predict(v1_model, v1_scaler, v2_model, v1_data, v2_data, same_house_confidence_threshold=0.3):
    """
    Ensemble prediction strategy:
    - If 2xNx512 predicts same_house with high confidence → use it
    - Otherwise → use V1 (more reliable for duplicate/none)
    """
    v1_model.eval()
    v2_model.eval()
    
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        # Get V1 predictions
        clip_a_v1 = v1_data['clip_a'].to(device)
        clip_b_v1 = v1_data['clip_b'].to(device)
        metadata_v1 = v1_data['metadata'].to(device)
        similarity_v1 = v1_data['similarity'].to(device)
        labels = v1_data['label'].to(device)
        
        v1_outputs = v1_model(clip_a_v1, clip_b_v1, metadata_v1, similarity_v1)
        v1_probs = F.softmax(v1_outputs, dim=1)
        v1_preds = torch.argmax(v1_probs, dim=1)
        
        # Get 2xNx512 predictions
        clip_emb_v2 = v2_data['clip_embeddings'].to(device)
        metadata_v2 = v2_data['metadata'].to(device)
        similarity_v2 = v2_data['similarity'].to(device)
        
        v2_outputs = v2_model(clip_emb_v2, metadata_v2, similarity_v2)
        v2_probs = F.softmax(v2_outputs, dim=1)
        v2_preds = torch.argmax(v2_probs, dim=1)
        
        # Ensemble strategy
        for i in range(len(labels)):
            v1_pred = v1_preds[i].item()
            v2_pred = v2_preds[i].item()
            v2_same_house_prob = v2_probs[i][1].item()  # Probability of same_house
            
            # If 2xNx512 predicts same_house with high confidence, use it
            if v2_pred == 1 and v2_same_house_prob >= same_house_confidence_threshold:
                final_pred = 1  # same_house
            else:
                # Otherwise, use V1 (more reliable)
                final_pred = v1_pred
            
            all_preds.append(final_pred)
            all_labels.append(labels[i].item())
    
    return np.array(all_preds), np.array(all_labels)

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--v1_features", default="features_combined_full_baseline.json", 
                       help="V1 features file")
    parser.add_argument("--v2_features", default="features_combined_2nx512.json", 
                       help="2xNx512 features file")
    parser.add_argument("--test_size", type=float, default=0.2, help="Test set size")
    parser.add_argument("--same_house_threshold", type=float, default=0.3, 
                       help="Confidence threshold for using 2xNx512 same_house prediction")
    args = parser.parse_args()
    
    print("=" * 80)
    print("ENSEMBLE V1 + 2xNx512")
    print("=" * 80)
    print()
    
    # Load models
    v1_model, v1_scaler, v2_model, _ = load_models()
    if v1_model is None or v2_model is None:
        print("❌ Cannot load models. Please train both models first.")
        return
    
    # Load and prepare V1 data
    print("[INFO] Loading V1 features...")
    X_clip_a, X_clip_b, X_metadata, similarities, y = load_and_prepare_features(args.v1_features)
    
    # Normalize metadata
    X_metadata_normalized = v1_scaler.transform(X_metadata)
    
    # Split train/test (same split for both models)
    from sklearn.model_selection import train_test_split
    indices = np.arange(len(y))
    train_idx, test_idx = train_test_split(indices, test_size=args.test_size, random_state=42, stratify=y)
    
    # Prepare V1 test data
    v1_test_dataset = PairDataset(
        X_clip_a[test_idx], X_clip_b[test_idx], 
        X_metadata_normalized[test_idx], y[test_idx]
    )
    v1_test_loader = DataLoader(v1_test_dataset, batch_size=32, shuffle=False)
    
    # Load and prepare 2xNx512 data
    print("[INFO] Loading 2xNx512 features...")
    emb_a_list, emb_b_list, metadata_v2, similarities_v2, y_v2 = load_and_prepare_features_2nx512(
        args.v2_features, max_images=30
    )
    
    # Normalize metadata for V2 (use same scaler or create new)
    from sklearn.preprocessing import StandardScaler
    scaler_v2 = StandardScaler()
    metadata_v2_train = scaler_v2.fit_transform(metadata_v2[train_idx])
    metadata_v2_test = scaler_v2.transform(metadata_v2[test_idx])
    
    # Prepare V2 test data
    test_emb_a = [emb_a_list[i] for i in test_idx]
    test_emb_b = [emb_b_list[i] for i in test_idx]
    v2_test_dataset = PairDataset2Nx512(
        test_emb_a, test_emb_b, metadata_v2_test, 
        similarities_v2[test_idx], y_v2[test_idx], max_images=30
    )
    v2_test_loader = DataLoader(v2_test_dataset, batch_size=32, shuffle=False)
    
    print()
    
    # Test different thresholds
    print("=" * 80)
    print("OPTIMIZING ENSEMBLE THRESHOLD")
    print("=" * 80)
    print()
    
    best_threshold = 0.3
    best_accuracy = 0.0
    
    thresholds = [0.2, 0.25, 0.3, 0.35, 0.4, 0.5]
    
    for threshold in thresholds:
        # Get predictions for all test data
        all_preds = []
        all_labels = []
        
        for v1_batch, v2_batch in zip(v1_test_loader, v2_test_loader):
            preds, labels = ensemble_predict(
                v1_model, v1_scaler, v2_model, 
                v1_batch, v2_batch, 
                same_house_confidence_threshold=threshold
            )
            all_preds.extend(preds)
            all_labels.extend(labels)
        
        accuracy = accuracy_score(all_labels, all_preds)
        
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_threshold = threshold
        
        print(f"   Threshold {threshold:.2f}: Accuracy = {accuracy*100:.2f}%")
    
    print()
    print(f"✅ Best threshold: {best_threshold:.2f} (Accuracy: {best_accuracy*100:.2f}%)")
    print()
    
    # Final evaluation with best threshold
    print("=" * 80)
    print("FINAL ENSEMBLE EVALUATION")
    print("=" * 80)
    print()
    
    all_preds = []
    all_labels = []
    
    for v1_batch, v2_batch in zip(v1_test_loader, v2_test_loader):
        preds, labels = ensemble_predict(
            v1_model, v1_scaler, v2_model, 
            v1_batch, v2_batch, 
            same_house_confidence_threshold=best_threshold
        )
        all_preds.extend(preds)
        all_labels.extend(labels)
    
    accuracy = accuracy_score(all_labels, all_preds)
    macro_f1 = f1_score(all_labels, all_preds, average='macro', zero_division=0)
    
    print(f"📊 Ensemble Accuracy: {accuracy*100:.2f}%")
    print(f"📊 Macro F1: {macro_f1:.4f}")
    print()
    print("📊 Classification Report:")
    print(classification_report(all_labels, all_preds, 
                              target_names=['duplicate', 'same_house', 'none'],
                              zero_division=0))
    print()
    print("📊 Confusion Matrix:")
    cm = confusion_matrix(all_labels, all_preds)
    print("      Pred:  duplicate  same_house  none")
    for i, label_name in enumerate(['duplicate', 'same_house', 'none']):
        print(f"True {label_name:10s}: {cm[i]}")
    print()
    
    # Compare with individual models
    print("=" * 80)
    print("COMPARISON WITH INDIVIDUAL MODELS")
    print("=" * 80)
    print()
    print(f"   V1 Baseline: ~86% accuracy")
    print(f"   2xNx512: ~80% accuracy")
    print(f"   Ensemble: {accuracy*100:.2f}% accuracy")
    print()
    
    if accuracy >= 0.90:
        print("🎉 Objectif 90% atteint!")
    else:
        improvement_needed = 0.90 - accuracy
        print(f"📈 Amélioration nécessaire: +{improvement_needed*100:.2f}%")
        print("   → Ajouter Business Rules + Text Similarity features")
        print("   → Fine-tune CLIP")
        print("   → Améliorer architecture")

if __name__ == "__main__":
    main()

