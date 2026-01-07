# -*- coding: utf-8 -*-
"""
Classes pour l'entraînement des modèles
"""
import os
import json
import numpy as np
from typing import List, Dict, Optional, Tuple
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import time

from .base import StepProcessor
from .config import ProjectConfig

try:
    from catboost import CatBoostClassifier, Pool
    CATBOOST_AVAILABLE = True
except ImportError:
    CATBOOST_AVAILABLE = False

try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False


class FeatureExtractor(StepProcessor):
    """Extrait les features pour l'entraînement"""
    
    def __init__(self, config: Optional[ProjectConfig] = None):
        super().__init__(config, step_name="FeatureExtraction")
    
    def extract_features_from_clip(
        self,
        features_file: str,
        dataset_file: str,
        agency_mapping_file: Optional[str] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Extrait les features depuis les embeddings CLIP et métadonnées
        
        Returns:
            (X, y) où X est un array (n_samples, n_features) et y est un array (n_samples,)
        """
        self.logger.info(f"Extracting features from {features_file}")
        
        # Charger les features CLIP
        with open(features_file, 'r', encoding='utf-8') as f:
            clip_data = json.load(f)
        
        clip_features = clip_data.get('features', []) if isinstance(clip_data, dict) else clip_data
        
        # Charger le dataset pour les métadonnées
        with open(dataset_file, 'r', encoding='utf-8') as f:
            dataset_data = json.load(f)
        
        # Créer un lookup pour les métadonnées
        metadata_lookup = {}
        for pair in dataset_data.get('pairs', []):
            listing_a_id = str(pair['listing_a']['listing_id']).strip()
            listing_b_id = str(pair['listing_b']['listing_id']).strip()
            if listing_a_id > listing_b_id:
                pair_id = (listing_b_id, listing_a_id)
            else:
                pair_id = (listing_a_id, listing_b_id)
            metadata_lookup[pair_id] = {
                'a': pair['listing_a'],
                'b': pair['listing_b'],
                'label': pair.get('label')
            }
        
        # Charger le mapping d'agence si disponible
        agency_mapping = {}
        if agency_mapping_file and os.path.exists(agency_mapping_file):
            with open(agency_mapping_file, 'r', encoding='utf-8') as f:
                agency_data = json.load(f)
            agency_mapping = agency_data.get('agency_mapping', {})
        
        # Extraire les features
        all_features = []
        all_labels = []
        
        for feat in clip_features:
            listing_a_id = str(feat.get('listing_a_id', '')).strip()
            listing_b_id = str(feat.get('listing_b_id', '')).strip()
            
            if listing_a_id > listing_b_id:
                pair_id = (listing_b_id, listing_a_id)
            else:
                pair_id = (listing_a_id, listing_b_id)
            
            if pair_id not in metadata_lookup:
                continue
            
            label = metadata_lookup[pair_id]['label']
            if label not in ['same_house', 'duplicate', 'none']:
                continue
            
            listing_a = metadata_lookup[pair_id]['a']
            listing_b = metadata_lookup[pair_id]['b']
            
            embeddings_a = feat.get('embeddings_a', [])
            embeddings_b = feat.get('embeddings_b', [])
            
            if not embeddings_a or not embeddings_b:
                continue
            
            # Calculer les similarités CLIP (Hungarian algorithm)
            clip_features_vec = self._calculate_clip_similarities(embeddings_a, embeddings_b)
            
            # Extraire les features métadonnées
            metadata_features = self._extract_metadata_features(listing_a, listing_b, agency_mapping)
            
            # Combiner toutes les features
            feature_vector = metadata_features + clip_features_vec
            
            all_features.append(feature_vector)
            
            label_to_int = {'duplicate': 0, 'same_house': 1, 'none': 2}
            all_labels.append(label_to_int[label])
        
        X = np.array(all_features)
        y = np.array(all_labels)
        
        self.logger.info(f"Extracted features: {X.shape[0]} samples, {X.shape[1]} features")
        
        return X, y
    
    def _calculate_clip_similarities(self, embeddings_a: List, embeddings_b: List, top_k: int = 5) -> List[float]:
        """Calcule les similarités CLIP avec Hungarian algorithm"""
        from scipy.optimize import linear_sum_assignment
        
        if not embeddings_a or not embeddings_b:
            return [0.0] * (1 + top_k * 2)  # highest + hungarian_top_k + max_pooling_top_k
        
        emb_a = np.array(embeddings_a)
        emb_b = np.array(embeddings_b)
        
        # Normaliser
        emb_a_norm = emb_a / (np.linalg.norm(emb_a, axis=1, keepdims=True) + 1e-8)
        emb_b_norm = emb_b / (np.linalg.norm(emb_b, axis=1, keepdims=True) + 1e-8)
        
        # Matrice de similarité
        similarity_matrix = np.dot(emb_a_norm, emb_b_norm.T)
        
        # Highest similarity
        highest_similarity = float(np.max(similarity_matrix))
        
        # Max pooling top-k
        max_pooling_top_k = sorted(
            np.max(similarity_matrix, axis=1).tolist() + 
            np.max(similarity_matrix, axis=0).tolist(), 
            reverse=True
        )[:top_k]
        while len(max_pooling_top_k) < top_k:
            max_pooling_top_k.append(0.0)
        
        # Hungarian matching top-k
        try:
            row_ind, col_ind = linear_sum_assignment(similarity_matrix, maximize=True)
        except TypeError:
            row_ind, col_ind = linear_sum_assignment(-similarity_matrix)
        
        matched_similarities = similarity_matrix[row_ind, col_ind]
        hungarian_top_k = sorted(matched_similarities, reverse=True)[:top_k]
        while len(hungarian_top_k) < top_k:
            hungarian_top_k.append(0.0)
        
        # Combiner: highest + hungarian_top_k + max_pooling_top_k
        features = [highest_similarity] + hungarian_top_k + max_pooling_top_k
        
        return features
    
    def _extract_metadata_features(self, listing_a: Dict, listing_b: Dict, agency_mapping: Dict) -> List[float]:
        """Extrait les features métadonnées (27 features)"""
        features = {}
        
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
        
        # Location features
        features['same_postal_code'] = 1.0 if postal_code_a and postal_code_b and postal_code_a == postal_code_b else 0.0
        features['same_city'] = 1.0 if city_a and city_b and city_a.lower() == city_b.lower() else 0.0
        features['same_region'] = 1.0 if features['same_postal_code'] or features['same_city'] else 0.0
        features['same_source'] = 1.0 if source_a and source_b and source_a == source_b else 0.0
        
        # Agency features
        listing_a_id = listing_a.get('listing_id', '')
        listing_b_id = listing_b.get('listing_id', '')
        agency_a = agency_mapping.get(listing_a_id, None) if agency_mapping else None
        agency_b = agency_mapping.get(listing_b_id, None) if agency_mapping else None
        
        if agency_a and agency_b:
            features['same_agency'] = 1.0 if agency_a == agency_b else 0.0
        else:
            features['same_agency'] = -1.0
        
        # Address features
        features['same_address'] = 1.0 if address_hash_a and address_hash_b and address_hash_a == address_hash_b else 0.0
        
        # Individual values
        features['price_a'] = price_a if price_a else -1.0
        features['price_b'] = price_b if price_b else -1.0
        features['sqm_a'] = sqm_a if sqm_a else -1.0
        features['sqm_b'] = sqm_b if sqm_b else -1.0
        features['rooms_a'] = rooms_a if rooms_a else -1.0
        features['rooms_b'] = rooms_b if rooms_b else -1.0
        
        # Retourner dans l'ordre fixe (27 features)
        feature_order = [
            'price_diff', 'price_ratio', 'sqm_diff', 'sqm_ratio', 'rooms_diff',
            'same_postal_code', 'same_city', 'same_region', 'same_source', 'same_agency', 'same_address',
            'price_a', 'price_b', 'sqm_a', 'sqm_b', 'rooms_a', 'rooms_b'
        ]
        
        return [features.get(key, 0.0) for key in feature_order]
    
    def process(self, features_file: str, dataset_file: str, agency_mapping_file: Optional[str] = None) -> Tuple[np.ndarray, np.ndarray]:
        """Process principal"""
        return self.extract_features_from_clip(features_file, dataset_file, agency_mapping_file)


class ModelTrainer(StepProcessor):
    """Entraîne les modèles de classification"""
    
    def __init__(self, config: Optional[ProjectConfig] = None):
        super().__init__(config, step_name="ModelTraining")
        self.feature_extractor = FeatureExtractor(config)
    
    def train_ensemble(
        self,
        features_file: str,
        dataset_file: str,
        agency_mapping_file: Optional[str] = None,
        test_size: float = 0.2,
        val_size: float = 0.15,
        random_state: int = 42
    ) -> Dict:
        """
        Entraîne un ensemble CatBoost + XGBoost
        
        Returns:
            Dict avec les résultats de l'entraînement
        """
        self.logger.info("Training ensemble model (CatBoost + XGBoost)")
        
        # Extraire les features
        X, y = self.feature_extractor.extract_features_from_clip(
            features_file, dataset_file, agency_mapping_file
        )
        
        # Split train/test
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        
        # Split train/val
        X_train_final, X_val, y_train_final, y_val = train_test_split(
            X_train, y_train, test_size=val_size, random_state=random_state, stratify=y_train
        )
        
        self.logger.info(f"Train: {len(X_train_final)}, Val: {len(X_val)}, Test: {len(X_test)}")
        
        results = {}
        
        # Entraîner CatBoost
        if CATBOOST_AVAILABLE:
            catboost_model, catboost_results = self._train_catboost(
                X_train_final, y_train_final, X_val, y_val, X_test, y_test
            )
            results['catboost'] = catboost_results
            results['catboost_model'] = catboost_model
        else:
            self.logger.warning("CatBoost not available")
        
        # Entraîner XGBoost
        if XGBOOST_AVAILABLE:
            xgboost_model, xgboost_results = self._train_xgboost(
                X_train_final, y_train_final, X_val, y_val, X_test, y_test
            )
            results['xgboost'] = xgboost_results
            results['xgboost_model'] = xgboost_model
        else:
            self.logger.warning("XGBoost not available")
        
        # Ensemble
        if CATBOOST_AVAILABLE and XGBOOST_AVAILABLE:
            ensemble_results = self._train_ensemble(
                results['catboost_model'], results['xgboost_model'],
                X_test, y_test
            )
            results['ensemble'] = ensemble_results
        
        return results
    
    def _train_catboost(self, X_train, y_train, X_val, y_val, X_test, y_test):
        """Entraîne CatBoost"""
        self.logger.info("Training CatBoost...")
        
        # Calculer les class weights
        from collections import Counter
        total = len(y_train)
        label_counts = Counter(y_train)
        
        class_weights = {}
        same_house_multiplier = 0.12
        
        for label_val in [0, 1, 2]:
            count = label_counts.get(label_val, 1)
            if label_val == 1:  # same_house
                base_weight = total / count
                weight = base_weight * same_house_multiplier
            elif label_val == 2:  # none
                weight = total / (2 * count)
            else:  # duplicate
                weight = total / (4 * count)
            class_weights[label_val] = weight
        
        model = CatBoostClassifier(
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
        
        train_pool = Pool(X_train, y_train)
        val_pool = Pool(X_val, y_val)
        
        start_time = time.time()
        model.fit(train_pool, eval_set=val_pool, plot=False)
        training_time = time.time() - start_time
        
        # Prédictions
        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        
        results = {
            'accuracy': accuracy,
            'training_time': training_time,
            'predictions': y_pred,
            'probabilities': y_proba
        }
        
        self.logger.info(f"CatBoost accuracy: {accuracy:.4f}")
        
        return model, results
    
    def _train_xgboost(self, X_train, y_train, X_val, y_val, X_test, y_test):
        """Entraîne XGBoost"""
        self.logger.info("Training XGBoost...")
        
        from sklearn.utils.class_weight import compute_sample_weight
        sample_weights = compute_sample_weight('balanced', y_train)
        
        model = xgb.XGBClassifier(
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
        model.fit(
            X_train, y_train,
            sample_weight=sample_weights,
            eval_set=[(X_val, y_val)],
            verbose=50
        )
        training_time = time.time() - start_time
        
        # Prédictions
        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        
        results = {
            'accuracy': accuracy,
            'training_time': training_time,
            'predictions': y_pred,
            'probabilities': y_proba
        }
        
        self.logger.info(f"XGBoost accuracy: {accuracy:.4f}")
        
        return model, results
    
    def _train_ensemble(self, catboost_model, xgboost_model, X_test, y_test):
        """Entraîne l'ensemble"""
        self.logger.info("Training ensemble...")
        
        catboost_proba = catboost_model.predict_proba(X_test)
        xgboost_proba = xgboost_model.predict_proba(X_test)
        
        # Optimiser les poids
        best_accuracy = 0.0
        best_cat_weight = 0.5
        
        for cat_weight in np.arange(0.3, 0.8, 0.05):
            xgb_weight = 1.0 - cat_weight
            ensemble_proba = cat_weight * catboost_proba + xgb_weight * xgboost_proba
            ensemble_pred = np.argmax(ensemble_proba, axis=1)
            accuracy = accuracy_score(y_test, ensemble_pred)
            
            if accuracy > best_accuracy:
                best_accuracy = accuracy
                best_cat_weight = cat_weight
        
        # Prédictions finales
        best_xgb_weight = 1.0 - best_cat_weight
        ensemble_proba = best_cat_weight * catboost_proba + best_xgb_weight * xgboost_proba
        ensemble_pred = np.argmax(ensemble_proba, axis=1)
        ensemble_accuracy = accuracy_score(y_test, ensemble_pred)
        
        results = {
            'accuracy': ensemble_accuracy,
            'catboost_weight': best_cat_weight,
            'xgboost_weight': best_xgb_weight,
            'predictions': ensemble_pred,
            'probabilities': ensemble_proba
        }
        
        self.logger.info(f"Ensemble accuracy: {ensemble_accuracy:.4f} (weights: {best_cat_weight:.2f}/{best_xgb_weight:.2f})")
        
        return results
    
    def process(self, features_file: str, dataset_file: str, agency_mapping_file: Optional[str] = None, test_size: float = 0.2, val_size: float = 0.15, random_state: int = 42) -> Dict:
        """Process principal"""
        return self.train_ensemble(features_file, dataset_file, agency_mapping_file, test_size, val_size, random_state)

