"""
CNN training utilities
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from typing import Tuple
import numpy as np


def train_cnn_epoch(model, train_loader, criterion, optimizer, device):
    """Train CNN for one epoch"""
    model.train()
    total_loss = 0
    for batch in train_loader:
        listing_a = batch['listing_a_images'].to(device)
        listing_b = batch['listing_b_images'].to(device)
        labels = batch['label'].to(device)
        optimizer.zero_grad()
        outputs = model(listing_a, listing_b)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(train_loader)


def predict_cnn_batch(model, loader, device, return_proba=False):
    """Make predictions with CNN"""
    model.eval()
    predictions = []
    with torch.no_grad():
        for batch in loader:
            listing_a = batch['listing_a_images'].to(device)
            listing_b = batch['listing_b_images'].to(device)
            outputs = model(listing_a, listing_b)
            if return_proba:
                probs = torch.softmax(outputs, dim=1)
                predictions.extend(probs.cpu().numpy())
            else:
                preds = torch.argmax(outputs, dim=1)
                predictions.extend(preds.cpu().numpy())
    return np.array(predictions)

