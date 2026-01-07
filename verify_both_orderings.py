#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Vérifier l'ordering pour les deux méthodes: Max Pooling et Hungarian
"""

import json
import numpy as np
from typing import List, Tuple, Dict
import sys
from scipy.optimize import linear_sum_assignment

def compute_similarity_matrix(emb_a: np.ndarray, emb_b: np.ndarray) -> np.ndarray:
    """Compute cosine similarity matrix between embeddings"""
    # Normalize
    emb_a_norm = emb_a / (np.linalg.norm(emb_a, axis=1, keepdims=True) + 1e-8)
    emb_b_norm = emb_b / (np.linalg.norm(emb_b, axis=1, keepdims=True) + 1e-8)
    # Cosine similarity
    return np.dot(emb_a_norm, emb_b_norm.T)

def verify_max_pooling_ordering(
    embeddings_a: List,
    embeddings_b: List,
    pair_id: str
) -> Tuple[bool, dict]:
    """
    Vérifie que les embeddings sont bien ordonnés par Max Pooling (similarité maximale)
    """
    if not embeddings_a or not embeddings_b:
        return True, {"error": "Empty embeddings"}
    
    emb_a = np.array(embeddings_a, dtype=np.float32)
    emb_b = np.array(embeddings_b, dtype=np.float32)
    
    # Compute similarity matrix
    sim_matrix = compute_similarity_matrix(emb_a, emb_b)
    
    # Max pooling: max similarity for each image
    max_sim_a = np.max(sim_matrix, axis=1)  # Max similarity for each image in A
    max_sim_b = np.max(sim_matrix, axis=0)  # Max similarity for each image in B
    
    # Check if sorted descending (most similar first)
    is_ordered_a = np.all(max_sim_a[:-1] >= max_sim_a[1:])  # All pairs are descending
    is_ordered_b = np.all(max_sim_b[:-1] >= max_sim_b[1:])
    
    stats = {
        "pair_id": pair_id,
        "num_images_a": len(embeddings_a),
        "num_images_b": len(embeddings_b),
        "is_ordered_a": bool(is_ordered_a),
        "is_ordered_b": bool(is_ordered_b),
        "is_fully_ordered": bool(is_ordered_a and is_ordered_b),
        "max_similarities_a": max_sim_a.tolist(),
        "max_similarities_b": max_sim_b.tolist(),
        "mean_similarity_a": float(np.mean(max_sim_a)),
        "mean_similarity_b": float(np.mean(max_sim_b)),
        "max_similarity_overall": float(np.max(sim_matrix)),
        "min_similarity_overall": float(np.min(sim_matrix))
    }
    
    return is_ordered_a and is_ordered_b, stats

def verify_hungarian_matching(
    matched_pairs: List,
    embeddings_a: List,
    embeddings_b: List,
    pair_id: str
) -> Tuple[bool, dict]:
    """
    Vérifie que le matching Hungarian est optimal
    """
    if not matched_pairs or not embeddings_a or not embeddings_b:
        return True, {"error": "Empty data"}
    
    emb_a = np.array(embeddings_a, dtype=np.float32)
    emb_b = np.array(embeddings_b, dtype=np.float32)
    
    # Compute similarity matrix
    sim_matrix = compute_similarity_matrix(emb_a, emb_b)
    
    # Apply Hungarian algorithm to verify optimality
    row_ind, col_ind = linear_sum_assignment(sim_matrix, maximize=True)
    optimal_similarities = sim_matrix[row_ind, col_ind]
    
    # Get similarities from matched pairs
    matched_similarities = []
    for pair in matched_pairs:
        if len(pair) == 2 and len(pair[0]) == 512 and len(pair[1]) == 512:
            emb_a_idx = np.array(pair[0], dtype=np.float32)
            emb_b_idx = np.array(pair[1], dtype=np.float32)
            # Compute cosine similarity
            sim = np.dot(
                emb_a_idx / (np.linalg.norm(emb_a_idx) + 1e-8),
                emb_b_idx / (np.linalg.norm(emb_b_idx) + 1e-8)
            )
            matched_similarities.append(float(sim))
    
    # Check if matched pairs are optimal (should match Hungarian solution)
    total_matched_sim = sum(matched_similarities) if matched_similarities else 0.0
    total_optimal_sim = float(np.sum(optimal_similarities))
    
    # Check if pairs are sorted by similarity (descending)
    is_sorted = True
    if len(matched_similarities) > 1:
        is_sorted = all(matched_similarities[i] >= matched_similarities[i+1] 
                       for i in range(len(matched_similarities)-1))
    
    stats = {
        "pair_id": pair_id,
        "num_images_a": len(embeddings_a),
        "num_images_b": len(embeddings_b),
        "num_matched_pairs": len(matched_pairs),
        "is_sorted_by_similarity": bool(is_sorted),
        "matched_similarities": matched_similarities[:10],  # First 10
        "total_matched_similarity": float(total_matched_sim),
        "total_optimal_similarity": float(total_optimal_sim),
        "similarity_ratio": float(total_matched_sim / (total_optimal_sim + 1e-8)),
        "is_optimal": bool(abs(total_matched_sim - total_optimal_sim) < 0.01),  # Within 1%
        "max_similarity": float(np.max(sim_matrix)),
        "min_similarity": float(np.min(sim_matrix))
    }
    
    return is_sorted and stats["is_optimal"], stats

def verify_max_pooling_file(file_path: str, num_samples: int = 10):
    """Vérifier le fichier Max Pooling"""
    print("=" * 80)
    print("VÉRIFICATION MAX POOLING (ORDERING SIMPLE)")
    print("=" * 80)
    print()
    
    print(f"[INFO] Chargement: {file_path}")
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        features = data.get('features', [])
        print(f"✅ {len(features)} paires chargées")
    except FileNotFoundError:
        print(f"❌ Fichier non trouvé: {file_path}")
        return False
    except Exception as e:
        print(f"❌ Erreur: {e}")
        return False
    
    print()
    print("[INFO] Vérification de l'ordering...")
    print()
    
    total_pairs = len(features)
    ordered_count = 0
    not_ordered_count = 0
    all_stats = []
    
    for i, feat in enumerate(features):
        pair_id = feat.get('pair_id', f'pair_{i}')
        emb_a = feat.get('embeddings_a', [])
        emb_b = feat.get('embeddings_b', [])
        
        is_ordered, stats = verify_max_pooling_ordering(emb_a, emb_b, pair_id)
        all_stats.append(stats)
        
        if is_ordered:
            ordered_count += 1
        else:
            not_ordered_count += 1
            if not_ordered_count <= num_samples:
                print(f"⚠️  Paire {pair_id} NON ordonnée:")
                print(f"   A: {stats['is_ordered_a']}, B: {stats['is_ordered_b']}")
                print(f"   Similarités A: {[f'{s:.3f}' for s in stats['max_similarities_a'][:5]]}...")
                print(f"   Similarités B: {[f'{s:.3f}' for s in stats['max_similarities_b'][:5]]}...")
                print()
        
        if (i + 1) % 100 == 0:
            print(f"   Progress: {i+1}/{total_pairs} vérifiées...")
    
    print()
    print("=" * 80)
    print("RÉSULTATS MAX POOLING")
    print("=" * 80)
    print()
    print(f"📊 Total paires vérifiées: {total_pairs}")
    print(f"✅ Paires correctement ordonnées: {ordered_count} ({100*ordered_count/total_pairs:.1f}%)")
    print(f"❌ Paires non ordonnées: {not_ordered_count} ({100*not_ordered_count/total_pairs:.1f}%)")
    print()
    
    if all_stats:
        mean_sims_a = [s['mean_similarity_a'] for s in all_stats]
        mean_sims_b = [s['mean_similarity_b'] for s in all_stats]
        max_sims = [s['max_similarity_overall'] for s in all_stats]
        
        print("📊 Statistiques:")
        print(f"   Similarité moyenne (A): {np.mean(mean_sims_a):.4f} ± {np.std(mean_sims_a):.4f}")
        print(f"   Similarité moyenne (B): {np.mean(mean_sims_b):.4f} ± {np.std(mean_sims_b):.4f}")
        print(f"   Similarité max globale: {np.mean(max_sims):.4f} ± {np.std(max_sims):.4f}")
        print()
    
    return ordered_count == total_pairs

def verify_hungarian_file(file_path: str, num_samples: int = 10):
    """Vérifier le fichier Hungarian"""
    print("=" * 80)
    print("VÉRIFICATION HUNGARIAN MATCHING")
    print("=" * 80)
    print()
    
    print(f"[INFO] Chargement: {file_path}")
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        features = data.get('features', [])
        print(f"✅ {len(features)} paires chargées")
    except FileNotFoundError:
        print(f"❌ Fichier non trouvé: {file_path}")
        return False
    except Exception as e:
        print(f"❌ Erreur: {e}")
        return False
    
    print()
    print("[INFO] Vérification du matching Hungarian...")
    print()
    
    total_pairs = len(features)
    optimal_count = 0
    not_optimal_count = 0
    all_stats = []
    
    for i, feat in enumerate(features):
        pair_id = feat.get('pair_id', f'pair_{i}')
        matched_pairs = feat.get('matched_pairs', [])
        emb_a = feat.get('embeddings_a', [])
        emb_b = feat.get('embeddings_b', [])
        
        is_optimal, stats = verify_hungarian_matching(matched_pairs, emb_a, emb_b, pair_id)
        all_stats.append(stats)
        
        if is_optimal:
            optimal_count += 1
        else:
            not_optimal_count += 1
            if not_optimal_count <= num_samples:
                print(f"⚠️  Paire {pair_id} NON optimale:")
                print(f"   Sorted: {stats['is_sorted_by_similarity']}, Optimal: {stats['is_optimal']}")
                print(f"   Ratio: {stats['similarity_ratio']:.4f}")
                print(f"   Similarités: {[f'{s:.3f}' for s in stats['matched_similarities'][:5]]}...")
                print()
        
        if (i + 1) % 100 == 0:
            print(f"   Progress: {i+1}/{total_pairs} vérifiées...")
    
    print()
    print("=" * 80)
    print("RÉSULTATS HUNGARIAN")
    print("=" * 80)
    print()
    print(f"📊 Total paires vérifiées: {total_pairs}")
    print(f"✅ Paires optimales: {optimal_count} ({100*optimal_count/total_pairs:.1f}%)")
    print(f"❌ Paires non optimales: {not_optimal_count} ({100*not_optimal_count/total_pairs:.1f}%)")
    print()
    
    if all_stats:
        ratios = [s['similarity_ratio'] for s in all_stats]
        num_pairs = [s['num_matched_pairs'] for s in all_stats]
        
        print("📊 Statistiques:")
        print(f"   Ratio similarité moyen: {np.mean(ratios):.4f} ± {np.std(ratios):.4f}")
        print(f"   Nombre de paires moyen: {np.mean(num_pairs):.2f} ± {np.std(num_pairs):.2f}")
        print()
    
    return optimal_count == total_pairs

def main():
    import argparse
    parser = argparse.ArgumentParser(description="Vérifier l'ordering Max Pooling et Hungarian")
    parser.add_argument("--max-pooling-file", 
                       help="Fichier Max Pooling (features_clip_individual_ordered.json)",
                       default="features_clip_individual_ordered.json")
    parser.add_argument("--hungarian-file",
                       help="Fichier Hungarian (features_clip_hungarian_matched.json)",
                       default="features_clip_hungarian_matched.json")
    parser.add_argument("--samples", type=int, default=10,
                       help="Nombre d'exemples à afficher")
    parser.add_argument("--max-pooling-only", action="store_true",
                       help="Vérifier uniquement Max Pooling")
    parser.add_argument("--hungarian-only", action="store_true",
                       help="Vérifier uniquement Hungarian")
    args = parser.parse_args()
    
    print("=" * 80)
    print("VÉRIFICATION DES DEUX MÉTHODES D'ORDERING")
    print("=" * 80)
    print()
    
    max_pooling_ok = True
    hungarian_ok = True
    
    # Vérifier Max Pooling
    if not args.hungarian_only:
        print()
        max_pooling_ok = verify_max_pooling_file(args.max_pooling_file, args.samples)
    
    # Vérifier Hungarian
    if not args.max_pooling_only:
        print()
        hungarian_ok = verify_hungarian_file(args.hungarian_file, args.samples)
    
    # Résumé final
    print()
    print("=" * 80)
    print("RÉSUMÉ FINAL")
    print("=" * 80)
    print()
    if not args.hungarian_only:
        status_mp = "✅" if max_pooling_ok else "⚠️"
        print(f"{status_mp} Max Pooling: {'OK' if max_pooling_ok else 'Problèmes détectés'}")
    if not args.max_pooling_only:
        status_h = "✅" if hungarian_ok else "⚠️"
        print(f"{status_h} Hungarian: {'OK' if hungarian_ok else 'Problèmes détectés'}")
    print("=" * 80)

if __name__ == "__main__":
    main()

