"""
CLIP similarity feature extraction
"""
from typing import Tuple, List, Optional
import numpy as np
from scipy.optimize import linear_sum_assignment


def calculate_clip_similarities_hungarian(
    embeddings_a: Optional[np.ndarray],
    embeddings_b: Optional[np.ndarray],
    top_k: int = 5
) -> Tuple[float, List[float], List[float]]:
    """Calculate CLIP similarities using Hungarian algorithm"""
    if embeddings_a is None or embeddings_b is None or len(embeddings_a) == 0 or len(embeddings_b) == 0:
        return 0.0, [0.0] * top_k, [0.0] * top_k
    
    emb_a = np.array(embeddings_a)
    emb_b = np.array(embeddings_b)
    
    # Normalize
    emb_a_norm = emb_a / (np.linalg.norm(emb_a, axis=1, keepdims=True) + 1e-8)
    emb_b_norm = emb_b / (np.linalg.norm(emb_b, axis=1, keepdims=True) + 1e-8)
    
    # Similarity matrix
    similarity_matrix = np.dot(emb_a_norm, emb_b_norm.T)
    highest_similarity = float(np.max(similarity_matrix))
    
    # Max pooling top-k
    max_pooling_top_k = sorted(
        np.max(similarity_matrix, axis=1).tolist() + 
        np.max(similarity_matrix, axis=0).tolist(), 
        reverse=True
    )[:top_k]
    while len(max_pooling_top_k) < top_k:
        max_pooling_top_k.append(0.0)
    
    # Hungarian algorithm
    try:
        row_ind, col_ind = linear_sum_assignment(similarity_matrix, maximize=True)
    except TypeError:
        row_ind, col_ind = linear_sum_assignment(-similarity_matrix)
    
    matched_similarities = similarity_matrix[row_ind, col_ind]
    hungarian_top_k = sorted(matched_similarities, reverse=True)[:top_k]
    while len(hungarian_top_k) < top_k:
        hungarian_top_k.append(0.0)
    
    return highest_similarity, hungarian_top_k, max_pooling_top_k

