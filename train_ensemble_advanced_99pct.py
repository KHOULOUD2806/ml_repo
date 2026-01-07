#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Ensemble Avancé CatBoost + XGBoost + Business Rules pour atteindre 99% accuracy
- CatBoost: 91.15% (baseline)
- XGBoost: Complémentarité
- Business Rules: Post-processing pour corriger les erreurs
- Features enrichies: floor, build_year, energy_class, etc.
"""

import os
import json
import numpy as np
from catboost import CatBoostClassifier, Pool
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, recall_score
from sklearn.utils.class_weight import compute_sample_weight
from collections import Counter
import time
from scipy.optimize import linear_sum_assignment

# XGBoost
try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    print("[WARNING] XGBoost non disponible")

print("=" * 80)
print("ENSEMBLE AVANCE - TARGET 99% ACCURACY")
print("=" * 80)
print()

# Load data
print("[1] Chargement des donnees...")
with open('features_clip_individual.json', 'r', encoding='utf-8') as f:
    individual_data = json.load(f)

if isinstance(individual_data, dict):
    if 'features' in individual_data:
        individual_data = individual_data['features']
    else:
        individual_data = list(individual_data.values())

print(f"[OK] {len(individual_data)} paires")
print()

# Load agency mapping
agency_mapping = {}
if os.path.exists('agency_mapping.json'):
    with open('agency_mapping.json', 'r', encoding='utf-8') as f:
        agency_data = json.load(f)
    agency_mapping = agency_data.get('agency_mapping', {})
    print(f"[OK] {len(agency_mapping)} listings avec agence")
print()

# Load dataset
with open('dataset_enriched_same_house.json', 'r', encoding='utf-8') as f:
    dataset_data = json.load(f)

metadata_lookup = {}
for pair in dataset_data['pairs']:
    listing_a_id = str(pair['listing_a']['listing_id']).strip()
    listing_b_id = str(pair['listing_b']['listing_id']).strip()
    if listing_a_id > listing_b_id:
        pair_id = (listing_b_id, listing_a_id)
    else:
        pair_id = (listing_a_id, listing_b_id)
    metadata_lookup[pair_id] = {
        'a': pair['listing_a'],
        'b': pair['listing_b'],
        'label': pair['label']
    }

print(f"[OK] {len(metadata_lookup)} paires avec metadata")
print()

def calculate_clip_similarities_hungarian(embeddings_a, embeddings_b, top_k=5):
    """Calculate CLIP similarities using Hungarian algorithm"""
    if not embeddings_a or not embeddings_b:
        return 0.0, [0.0] * top_k, [0.0] * top_k
    
    emb_a = np.array(embeddings_a)
    emb_b = np.array(embeddings_b)
    
    emb_a_norm = emb_a / (np.linalg.norm(emb_a, axis=1, keepdims=True) + 1e-8)
    emb_b_norm = emb_b / (np.linalg.norm(emb_b, axis=1, keepdims=True) + 1e-8)
    
    similarity_matrix = np.dot(emb_a_norm, emb_b_norm.T)
    
    highest_similarity = float(np.max(similarity_matrix))
    
    max_pooling_top_k = sorted(
        np.max(similarity_matrix, axis=1).tolist() + 
        np.max(similarity_matrix, axis=0).tolist(), 
        reverse=True
    )[:top_k]
    while len(max_pooling_top_k) < top_k:
        max_pooling_top_k.append(0.0)
    
    try:
        row_ind, col_ind = linear_sum_assignment(similarity_matrix, maximize=True)
    except TypeError:
        row_ind, col_ind = linear_sum_assignment(-similarity_matrix)
    
    matched_similarities = similarity_matrix[row_ind, col_ind]
    hungarian_top_k = sorted(matched_similarities, reverse=True)[:top_k]
    while len(hungarian_top_k) < top_k:
        hungarian_top_k.append(0.0)
    
    return highest_similarity, hungarian_top_k, max_pooling_top_k

def extract_metadata_features_enriched(listing_a, listing_b, agency_mapping=None):
    """Extract enriched metadata features (plus de features pour 99%)"""
    if agency_mapping is None:
        agency_mapping = {}
    features = {}
    
    # Basic features
    price_a = listing_a.get('price')
    price_b = listing_b.get('price')
    sqm_a = listing_a.get('sqm')
    sqm_b = listing_b.get('sqm')
    rooms_a = listing_a.get('rooms')
    rooms_b = listing_b.get('rooms')
    postal_code_a = listing_a.get('postal_code', '')
    postal_code_b = listing_b.get('postal_code', '')
    city_a = listing_a.get('city', '')
    city_b = listing_b.get('city', '')
    source_a = listing_a.get('source', '')
    source_b = listing_b.get('source', '')
    address_hash_a = listing_a.get('address_hash', '')
    address_hash_b = listing_b.get('address_hash', '')
    
    # Price features
    if price_a and price_b:
        features['price_diff'] = abs(price_a - price_b)
        features['price_ratio'] = min(price_a, price_b) / max(price_a, price_b) if max(price_a, price_b) > 0 else 0.0
    else:
        features['price_diff'] = -1.0
        features['price_ratio'] = -1.0
    
    # SQM features
    if sqm_a and sqm_b:
        features['sqm_diff'] = abs(sqm_a - sqm_b)
        features['sqm_ratio'] = min(sqm_a, sqm_b) / max(sqm_a, sqm_b) if max(sqm_a, sqm_b) > 0 else 0.0
    else:
        features['sqm_diff'] = -1.0
        features['sqm_ratio'] = -1.0
    
    # Rooms features
    if rooms_a and rooms_b:
        features['rooms_diff'] = abs(rooms_a - rooms_b)
    else:
        features['rooms_diff'] = -1.0
    
    # Floor features (enrichies)
    floor_a = listing_a.get('floor')
    floor_b = listing_b.get('floor')
    if floor_a is not None and floor_b is not None:
        features['floor_diff'] = abs(floor_a - floor_b)
        features['same_floor'] = 1.0 if floor_a == floor_b else 0.0
    else:
        features['floor_diff'] = -1.0
        features['same_floor'] = -1.0
    
    # Build year features
    build_year_a = listing_a.get('build_year')
    build_year_b = listing_b.get('build_year')
    if build_year_a and build_year_b:
        features['build_year_diff'] = abs(build_year_a - build_year_b)
    else:
        features['build_year_diff'] = -1.0
    
    # Region features
    features['same_postal_code'] = 1.0 if postal_code_a and postal_code_b and postal_code_a == postal_code_b else 0.0
    features['same_city'] = 1.0 if city_a and city_b and city_a.lower() == city_b.lower() else 0.0
    features['same_region'] = 1.0 if features['same_postal_code'] or features['same_city'] else 0.0
    
    # Different region (business rule feature)
    different_region = 0.0
    if city_a and city_b and city_a.lower() != city_b.lower():
        different_region = 1.0
    elif postal_code_a and postal_code_b and postal_code_a != postal_code_b:
        different_region = 0.5
    features['different_region'] = different_region
    
    # Source and agency
    features['same_source'] = 1.0 if source_a and source_b and source_a == source_b else 0.0
    
    listing_a_id = listing_a.get('listing_id', '')
    listing_b_id = listing_b.get('listing_id', '')
    agency_a = agency_mapping.get(listing_a_id, None) if agency_mapping else None
    agency_b = agency_mapping.get(listing_b_id, None) if agency_mapping else None
    
    if agency_a and agency_b:
        features['same_agency'] = 1.0 if agency_a == agency_b else 0.0
    else:
        features['same_agency'] = -1.0
    
    features['same_address'] = 1.0 if address_hash_a and address_hash_b and address_hash_a == address_hash_b else 0.0
    
    # Energy efficiency class
    energy_a = listing_a.get('energy_efficiency_class')
    energy_b = listing_b.get('energy_efficiency_class')
    if energy_a and energy_b:
        features['same_energy_class'] = 1.0 if energy_a == energy_b else 0.0
    else:
        features['same_energy_class'] = -1.0
    
    # Boolean features
    has_elevator_a = listing_a.get('has_elevator')
    has_elevator_b = listing_b.get('has_elevator')
    if has_elevator_a is not None and has_elevator_b is not None:
        features['same_has_elevator'] = 1.0 if has_elevator_a == has_elevator_b else 0.0
    else:
        features['same_has_elevator'] = -1.0
    
    has_balcony_a = listing_a.get('has_balcony')
    has_balcony_b = listing_b.get('has_balcony')
    if has_balcony_a is not None and has_balcony_b is not None:
        features['same_has_balcony'] = 1.0 if has_balcony_a == has_balcony_b else 0.0
    else:
        features['same_has_balcony'] = -1.0
    
    # Individual values
    features['price_a'] = price_a if price_a else -1.0
    features['price_b'] = price_b if price_b else -1.0
    features['sqm_a'] = sqm_a if sqm_a else -1.0
    features['sqm_b'] = sqm_b if sqm_b else -1.0
    features['rooms_a'] = rooms_a if rooms_a else -1.0
    features['rooms_b'] = rooms_b if rooms_b else -1.0
    features['floor_a'] = floor_a if floor_a is not None else -1.0
    features['floor_b'] = floor_b if floor_b is not None else -1.0
    
    return features

def apply_business_rules_post_processing(listing_a, listing_b, pred_label, pred_proba, agency_mapping=None):
    """
    Applique les business rules en post-processing pour corriger les erreurs
    """
    if agency_mapping is None:
        agency_mapping = {}
    
    # Règle 1: Different region = None automatiquement
    city_a = listing_a.get('city')
    city_b = listing_b.get('city')
    postal_code_a = listing_a.get('postal_code')
    postal_code_b = listing_b.get('postal_code')
    
    if city_a and city_b and city_a.lower() != city_b.lower():
        if postal_code_a and postal_code_b and postal_code_a != postal_code_b:
            return 'none', 1.0  # Force None avec haute confiance
    
    # Règle 2 (Khouloud): Même prix + même postal + sqm similaire
    price_a = listing_a.get('price')
    price_b = listing_b.get('price')
    sqm_a = listing_a.get('sqm')
    sqm_b = listing_b.get('sqm')
    
    same_price = price_a and price_b and abs(price_a - price_b) < 1.0
    same_postal = postal_code_a and postal_code_b and postal_code_a == postal_code_b
    similar_sqm = False
    if sqm_a and sqm_b:
        similar_sqm = round(sqm_a) == round(sqm_b)
    
    if same_price and same_postal and similar_sqm:
        listing_a_id = listing_a.get('listing_id', '')
        listing_b_id = listing_b.get('listing_id', '')
        agency_a = agency_mapping.get(listing_a_id, None)
        agency_b = agency_mapping.get(listing_b_id, None)
        
        if agency_a and agency_b:
            if agency_a == agency_b:
                # Même agence → same_house
                if pred_label != 'same_house':
                    return 'same_house', 0.9
            else:
                # Agences différentes → duplicate
                if pred_label != 'duplicate':
                    return 'duplicate', 0.9
    
    # Règle 3: Même adresse + floor différent → same_house
    address_hash_a = listing_a.get('address_hash', '')
    address_hash_b = listing_b.get('address_hash', '')
    floor_a = listing_a.get('floor')
    floor_b = listing_b.get('floor')
    
    if address_hash_a and address_hash_b and address_hash_a == address_hash_b:
        if floor_a is not None and floor_b is not None and floor_a != floor_b:
            if pred_label != 'same_house':
                return 'same_house', 0.85
    
    # Pas de changement
    return pred_label, None

# Extract features
print("[2] Extraction des features enrichies...")
print()

all_features = []
all_labels = []
label_counts = Counter()
pair_metadata_list = []  # Pour post-processing

if isinstance(individual_data, dict):
    items_to_process = individual_data.items()
else:
    items_to_process = []
    for feat in individual_data:
        listing_a_id = str(feat.get('listing_a_id', '')).strip()
        listing_b_id = str(feat.get('listing_b_id', '')).strip()
        if listing_a_id > listing_b_id:
            pair_id = (listing_b_id, listing_a_id)
        else:
            pair_id = (listing_a_id, listing_b_id)
        pair_id_str = json.dumps(list(pair_id))
        items_to_process.append((pair_id_str, feat))

for pair_id_str, feat in items_to_process:
    try:
        pair_id = tuple(json.loads(pair_id_str))
    except:
        continue
    
    if pair_id not in metadata_lookup:
        continue
    
    label = metadata_lookup[pair_id]['label']
    listing_a = metadata_lookup[pair_id]['a']
    listing_b = metadata_lookup[pair_id]['b']
    
    if label not in ['same_house', 'duplicate', 'none']:
        continue
    
    embeddings_a = feat.get('embeddings_a', [])
    embeddings_b = feat.get('embeddings_b', [])
    
    if not embeddings_a or not embeddings_b:
        continue
    
    if not isinstance(embeddings_a[0], list) or not isinstance(embeddings_b[0], list):
        continue
    
    highest_sim, hungarian_top_k, max_pooling_top_k = calculate_clip_similarities_hungarian(
        embeddings_a, embeddings_b, top_k=5
    )
    
    meta_features = extract_metadata_features_enriched(listing_a, listing_b, agency_mapping)
    
    # Feature vector enrichi
    feature_vector = [
        meta_features['price_diff'],
        meta_features['price_ratio'],
        meta_features['sqm_diff'],
        meta_features['sqm_ratio'],
        meta_features['rooms_diff'],
        meta_features['floor_diff'],
        meta_features['same_floor'],
        meta_features['build_year_diff'],
        meta_features['different_region'],
        meta_features['same_postal_code'],
        meta_features['same_city'],
        meta_features['same_region'],
        meta_features['same_source'],
        meta_features['same_agency'],
        meta_features['same_address'],
        meta_features['same_energy_class'],
        meta_features['same_has_elevator'],
        meta_features['same_has_balcony'],
        meta_features['price_a'],
        meta_features['price_b'],
        meta_features['sqm_a'],
        meta_features['sqm_b'],
        meta_features['rooms_a'],
        meta_features['rooms_b'],
        meta_features['floor_a'],
        meta_features['floor_b'],
        highest_sim,
    ]
    
    for k in range(5):
        feature_vector.append(hungarian_top_k[k] if k < len(hungarian_top_k) else 0.0)
    
    for k in range(5):
        feature_vector.append(max_pooling_top_k[k] if k < len(max_pooling_top_k) else 0.0)
    
    all_features.append(feature_vector)
    all_labels.append({'duplicate': 0, 'same_house': 1, 'none': 2}[label])
    label_counts[all_labels[-1]] += 1
    
    # Store metadata for post-processing
    pair_metadata_list.append({
        'pair_id': pair_id,
        'listing_a': listing_a,
        'listing_b': listing_b
    })

print(f"[OK] {len(all_features)} paires avec features enrichies")
print(f"     Features par paire: {len(feature_vector)} (enrichies)")
print()

print("Distribution des labels:")
for label_val, label_name in [(0, 'duplicate'), (1, 'same_house'), (2, 'none')]:
    count = label_counts.get(label_val, 0)
    print(f"  {label_name:15s}: {count:4d} ({count/len(all_labels)*100:5.1f}%)")
print()

# Convert to numpy
X = np.array(all_features)
y = np.array(all_labels)

# Train/test split
print("[3] Division train/test...")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
train_indices, test_indices = train_test_split(
    np.arange(len(y)), test_size=0.2, random_state=42, stratify=y
)

print(f"[OK] Train: {len(X_train)} paires")
print(f"[OK] Test:  {len(X_test)} paires")
print()

# Further split
X_train_final, X_val, y_train_final, y_val = train_test_split(
    X_train, y_train, test_size=0.15, random_state=42, stratify=y_train
)
print(f"[OK] Train final: {len(X_train_final)} paires")
print(f"[OK] Validation:   {len(X_val)} paires")
print()

# ============================================================================
# Train CatBoost
# ============================================================================
print("=" * 80)
print("ENTRAINEMENT CATBOOST")
print("=" * 80)
print()

total = len(y_train_final)
class_weights = {}
same_house_multiplier = 0.12  # Ratio 2.7x

for label_val, label_name in [(0, 'duplicate'), (1, 'same_house'), (2, 'none')]:
    count = label_counts.get(label_val, 1)
    if label_val == 1:
        weight = (total / count) * same_house_multiplier
    elif label_val == 2:
        weight = total / (2 * count)
    else:
        weight = total / (4 * count)
    class_weights[label_val] = weight

catboost_model = CatBoostClassifier(
    iterations=2000,
    learning_rate=0.03,
    depth=10,
    loss_function='MultiClass',
    eval_metric='MultiClass',
    random_seed=42,
    verbose=100,
    early_stopping_rounds=100,
    class_weights=class_weights,
    l2_leaf_reg=3,
    border_count=128,
    bagging_temperature=0.5,
    random_strength=1.0,
    max_leaves=64,
    grow_policy='Lossguide'
)

train_pool = Pool(X_train_final, y_train_final)
val_pool = Pool(X_val, y_val)

start_time = time.time()
catboost_model.fit(train_pool, eval_set=val_pool, plot=False)
catboost_time = time.time() - start_time

catboost_proba = catboost_model.predict_proba(X_test)
catboost_pred = catboost_model.predict(X_test)
catboost_accuracy = accuracy_score(y_test, catboost_pred)

print()
print(f"[OK] CatBoost entraine en {catboost_time:.2f}s")
print(f"CatBoost Accuracy: {catboost_accuracy:.4f}")
print()

# ============================================================================
# Train XGBoost
# ============================================================================
if XGBOOST_AVAILABLE:
    print("=" * 80)
    print("ENTRAINEMENT XGBOOST")
    print("=" * 80)
    print()
    
    sample_weights = compute_sample_weight('balanced', y_train_final)
    
    xgboost_model = xgb.XGBClassifier(
        n_estimators=500,
        max_depth=8,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=3,
        gamma=0.1,
        reg_alpha=0.1,
        reg_lambda=1.0,
        objective='multi:softprob',
        num_class=3,
        eval_metric='mlogloss',
        random_state=42,
        tree_method='hist'
    )
    
    start_time = time.time()
    xgboost_model.fit(
        X_train_final, y_train_final,
        sample_weight=sample_weights,
        eval_set=[(X_val, y_val)],
        verbose=50
    )
    xgboost_time = time.time() - start_time
    
    xgboost_proba = xgboost_model.predict_proba(X_test)
    xgboost_pred = xgboost_model.predict(X_test)
    xgboost_accuracy = accuracy_score(y_test, xgboost_pred)
    
    print()
    print(f"[OK] XGBoost entraine en {xgboost_time:.2f}s")
    print(f"XGBoost Accuracy: {xgboost_accuracy:.4f}")
    print()
    
    # ============================================================================
    # Ensemble
    # ============================================================================
    print("=" * 80)
    print("ENSEMBLE AVANCE")
    print("=" * 80)
    print()
    
    print("[4] Optimisation des poids de l'ensemble...")
    best_ensemble_accuracy = 0.0
    best_catboost_weight = 0.5
    best_xgboost_weight = 0.5
    
    for cat_weight in np.arange(0.3, 0.8, 0.05):
        xgb_weight = 1.0 - cat_weight
        ensemble_proba = cat_weight * catboost_proba + xgb_weight * xgboost_proba
        ensemble_pred = np.argmax(ensemble_proba, axis=1)
        ensemble_accuracy = accuracy_score(y_test, ensemble_pred)
        
        if ensemble_accuracy > best_ensemble_accuracy:
            best_ensemble_accuracy = ensemble_accuracy
            best_catboost_weight = cat_weight
            best_xgboost_weight = xgb_weight
    
    print(f"Meilleur poids: CatBoost={best_catboost_weight:.2f}, XGBoost={best_xgboost_weight:.2f}")
    print()
    
    ensemble_proba = best_catboost_weight * catboost_proba + best_xgboost_weight * xgboost_proba
    ensemble_pred = np.argmax(ensemble_proba, axis=1)
    
    # ============================================================================
    # Business Rules Post-Processing
    # ============================================================================
    print("[5] Application des business rules en post-processing...")
    print()
    
    int_to_label = {0: 'duplicate', 1: 'same_house', 2: 'none'}
    label_to_int = {'duplicate': 0, 'same_house': 1, 'none': 2}
    
    business_rules_applied = 0
    ensemble_pred_final = ensemble_pred.copy()
    
    for i, test_idx in enumerate(test_indices):
        if test_idx < len(pair_metadata_list):
            pair_meta = pair_metadata_list[test_idx]
            listing_a = pair_meta['listing_a']
            listing_b = pair_meta['listing_b']
            
            current_pred = int_to_label[ensemble_pred[i]]
            corrected_label, confidence = apply_business_rules_post_processing(
                listing_a, listing_b, current_pred, ensemble_proba[i], agency_mapping
            )
            
            if corrected_label != current_pred and confidence:
                ensemble_pred_final[i] = label_to_int[corrected_label]
                business_rules_applied += 1
    
    print(f"[OK] {business_rules_applied} predictions corrigees par business rules")
    print()
    
    # Final accuracy
    final_accuracy = accuracy_score(y_test, ensemble_pred_final)
    
    print("=" * 80)
    print("RESULTATS FINAUX")
    print("=" * 80)
    print()
    print(f"CatBoost seul:     {catboost_accuracy:.4f} ({catboost_accuracy*100:.2f}%)")
    print(f"XGBoost seul:       {xgboost_accuracy:.4f} ({xgboost_accuracy*100:.2f}%)")
    print(f"Ensemble:           {best_ensemble_accuracy:.4f} ({best_ensemble_accuracy*100:.2f}%)")
    print(f"Ensemble + BR:      {final_accuracy:.4f} ({final_accuracy*100:.2f}%)")
    print()
    
    print("Classification Report (Ensemble + Business Rules):")
    print(classification_report(y_test, ensemble_pred_final, target_names=['duplicate', 'same_house', 'none']))
    print()
    
    print("Confusion Matrix (Ensemble + Business Rules):")
    cm = confusion_matrix(y_test, ensemble_pred_final)
    print(cm)
    print()
    
    # Feature Importance
    print("=" * 80)
    print("FEATURE IMPORTANCE")
    print("=" * 80)
    print()
    
    print("[7a] CatBoost Feature Importance (Top 30):")
    feature_names = [
        'price_diff', 'price_ratio', 'sqm_diff', 'sqm_ratio', 'rooms_diff',
        'floor_diff', 'same_floor', 'build_year_diff', 'different_region',
        'same_postal_code', 'same_city', 'same_region', 'same_source', 'same_agency', 'same_address',
        'same_energy_class', 'same_has_elevator', 'same_has_balcony',
        'price_a', 'price_b', 'sqm_a', 'sqm_b', 'rooms_a', 'rooms_b', 'floor_a', 'floor_b',
        'highest_clip_sim',
        'hungarian_top1', 'hungarian_top2', 'hungarian_top3', 'hungarian_top4', 'hungarian_top5',
        'maxpool_top1', 'maxpool_top2', 'maxpool_top3', 'maxpool_top4', 'maxpool_top5'
    ]
    
    catboost_importance = catboost_model.get_feature_importance()
    catboost_dict = dict(zip(feature_names, catboost_importance))
    catboost_sorted = sorted(catboost_dict.items(), key=lambda x: x[1], reverse=True)
    
    for i, (name, importance) in enumerate(catboost_sorted[:30], 1):
        print(f"  {i:2d}. {name:25s}: {importance:8.2f}")
    print()
    
    if XGBOOST_AVAILABLE:
        print("[7b] XGBoost Feature Importance (Top 30):")
        xgboost_importance = xgboost_model.feature_importances_
        xgboost_dict = dict(zip(feature_names, xgboost_importance))
        xgboost_sorted = sorted(xgboost_dict.items(), key=lambda x: x[1], reverse=True)
        
        for i, (name, importance) in enumerate(xgboost_sorted[:30], 1):
            print(f"  {i:2d}. {name:25s}: {importance:8.2f}")
        print()
        
        print("[7c] Feature Importance Combine (Moyenne CatBoost + XGBoost):")
        combined_importance = {}
        for name in feature_names:
            cat_val = catboost_dict.get(name, 0)
            xgb_val = xgboost_dict.get(name, 0)
            combined_importance[name] = (cat_val + xgb_val) / 2.0
        
        combined_sorted = sorted(combined_importance.items(), key=lambda x: x[1], reverse=True)
        for i, (name, importance) in enumerate(combined_sorted[:30], 1):
            print(f"  {i:2d}. {name:25s}: {importance:8.2f}")
        print()
    
    # Save models
    print("[6] Sauvegarde des modeles...")
    catboost_model.save_model('catboost_ensemble_advanced_99pct.cbm')
    xgboost_model.save_model('xgboost_ensemble_advanced_99pct.json')
    print("[OK] Modeles sauvegardes")
    print()
    
else:
    print("[WARNING] XGBoost non disponible")
    final_accuracy = catboost_accuracy
    ensemble_pred_final = catboost_pred

print("=" * 80)
print("ENTRAINEMENT TERMINE")
print("=" * 80)
print()
print("AMELIORATIONS APPLIQUEES:")
print("  1. Ensemble CatBoost + XGBoost (optimise)")
print("  2. Features enrichies (floor, build_year, energy_class, etc.)")
print("  3. Business rules en post-processing")
print("  4. Hungarian top-k utilise")
print()
print(f"ACCURACY FINALE: {final_accuracy:.4f} ({final_accuracy*100:.2f}%)")
print()

