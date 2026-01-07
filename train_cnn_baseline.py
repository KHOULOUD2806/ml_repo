#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CNN Baseline - Version de base sans améliorations
Pour comparer avec les versions améliorées
"""

# Simply call train_cnn_model with use_attention=False
import sys
import os

# Add current directory to path
script_dir = os.path.dirname(os.path.abspath(__file__))
if script_dir not in sys.path:
    sys.path.insert(0, script_dir)

# Import main function
from train_cnn_model import main as train_main

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="CNN Baseline - Version de base")
    parser.add_argument("features_file", nargs="?", default="features_combined.json", help="Combined features JSON file")
    parser.add_argument("--test_size", type=float, default=0.2, help="Test set size (default: 0.2)")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size (default: 32)")
    parser.add_argument("--epochs", type=int, default=100, help="Number of epochs (default: 100)")
    parser.add_argument("--lr", type=float, default=0.001, help="Learning rate (default: 0.001)")
    parser.add_argument("--random_state", type=int, default=42, help="Random state (default: 42)")
    args = parser.parse_args()
    
    # Override use_attention to False for baseline
    args.use_attention = False
    
    # Set output filenames for baseline
    args.model_output = 'cnn_baseline_model.pth'
    args.scaler_output = 'cnn_baseline_scaler.pkl'
    args.results_output = 'cnn_baseline_results.json'
    
    print("=" * 80)
    print("CNN BASELINE - VERSION DE BASE")
    print("=" * 80)
    print("Configuration:")
    print("  - Business rules: NON")
    print("  - Text similarity: NON")
    print("  - Attention: NON")
    print()
    
    # Call main from train_cnn_model with our args
    train_main(args)

