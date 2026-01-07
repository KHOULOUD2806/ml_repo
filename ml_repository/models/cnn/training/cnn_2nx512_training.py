"""
CNN 2xNx512 training utilities
"""
import torch
import numpy as np


def train_2nx512_epoch(model, loader, criterion, optimizer, device):
    """Train 2Nx512 CNN for one epoch"""
    model.train()
    total_loss = 0
    for batch in loader:
        clip_emb = batch['clip_embeddings'].to(device)
        metadata = batch['metadata'].to(device)
        similarity = batch['similarity'].to(device)
        labels = batch['label'].to(device)
        optimizer.zero_grad()
        outputs = model(clip_emb, metadata, similarity)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(loader)


def predict_2nx512_batch(model, loader, device, return_proba=False):
    """Make predictions with 2Nx512 CNN"""
    model.eval()
    results = []
    with torch.no_grad():
        for batch in loader:
            clip_emb = batch['clip_embeddings'].to(device)
            metadata = batch['metadata'].to(device)
            similarity = batch['similarity'].to(device)
            outputs = model(clip_emb, metadata, similarity)
            if return_proba:
                results.extend(torch.softmax(outputs, dim=1).cpu().numpy())
            else:
                results.extend(torch.argmax(outputs, dim=1).cpu().numpy())
    return np.array(results)

