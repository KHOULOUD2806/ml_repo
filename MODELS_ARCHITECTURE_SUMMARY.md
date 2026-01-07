# Models Architecture Summary

## 1. CatBoost Baseline (91.15% accuracy)
**Architecture:**
- **Input:** 27 features
  - 16 metadata features: Price_Diff, Price_Ratio, SQM_Diff, SQM_Ratio, Rooms_Diff, Same_Postal_Code, Same_City, Same_Region, Same_Source, Same_Address, Price_A, Price_B, SQM_A, SQM_B, Rooms_A, Rooms_B
  - 11 CLIP similarity features: Highest similarity (max pooling), Hungarian top-5, Max pooling top-5
- **Algorithm:** CatBoost gradient boosting
- **Matching:** Hungarian algorithm for optimal 1-to-1 image matching
- **Class weights:** same_house 2.7x higher than duplicate
- **Hyperparameters:** depth=10, lr=0.03, max_leaves=64

---

## 2. Ensemble CatBoost + XGBoost (91.67% accuracy) ⭐ BEST
**Architecture:**
- **Input:** Same 27 features as CatBoost baseline
- **Models:** 
  - CatBoost (60% weight)
  - XGBoost (40% weight)
- **Ensemble:** Weighted average of probabilities
- **Optimization:** Grid search for optimal weights + threshold tuning for same_house class
- **Matching:** Hungarian algorithm

---

## 3. CNN Simple + Hungarian + Ensemble (90.10% accuracy)
**Architecture:**
- **CNN Component:**
  - `SimpleCNN`: MLP encoder (512→256→128) + AdaptiveAvgPool1d
  - `PairCNN`: Processes embeddings A & B separately, then concatenates and compares
  - Input: (B, N, 512) embeddings per listing
  - Output: (B, 64) comparison features
- **Features:** CNN features + metadata + Hungarian similarities
- **Models:** CatBoost + XGBoost on combined features
- **Matching:** Hungarian algorithm

---

## 4. Ensemble Advanced (89.58% accuracy)
**Architecture:**
- **Input:** 37 enriched features
  - All 27 baseline features
  - Additional: floor_diff, build_year_diff, same_energy_class, same_has_elevator, same_has_balcony, same_has_parking, etc.
- **Models:** CatBoost + XGBoost
- **Post-processing:** Business rules applied to ensemble predictions
  - Different region → None automatically
  - Khouloud's rule: Same price + postal code + property type + similar sqm → same_house if same agency, duplicate if different
- **Matching:** Hungarian algorithm

---

## 5. CNN + CatBoost + XGBoost Ensemble (90.10% accuracy)
**Architecture:**
- **CNN Feature Extractor:**
  - `CNNFeatureExtractor`: Conv1D layers (4 layers, 256 filters) + GlobalAvgPool + MLP (512→256→128)
  - `CNNPairFeatureExtractor`: Encodes A & B separately, then combines (diff, prod, abs_diff, sum, cosine_sim)
  - Input: (B, N, 512) embeddings
  - Output: (B, 128) CNN features
- **Features:** CNN features (128) + metadata (27) + Hungarian similarities (11) = 166 total
- **Models:** 
  - CatBoost on combined features
  - XGBoost on combined features
  - CNN-only XGBoost (for comparison)
- **Ensemble:** Weighted combination of all 3 models
- **Matching:** Hungarian algorithm


## 7. XGBoost Standalone (87.22% accuracy)
**Architecture:**
- **Input:** Same 27 features as CatBoost
- **Algorithm:** XGBoost gradient boosting
- **Note:** High accuracy but low same_house recall (8%)

---

## 8. Business Rules (44.47% accuracy)
**Architecture:**
- **Input:** Metadata only
- **Algorithm:** Rule-based classifier (no ML)
- **Rules:** Hardcoded business logic

---

## Key Differences

| Model | Features | Matching | Ensemble | Best Accuracy |
|-------|----------|----------|----------|---------------|
| CatBoost Baseline | 27 | Hungarian | No | 91.15% |
| CatBoost + XGBoost | 27 | Hungarian | Yes (2 models) | **91.67%** ⭐ |
| CNN Simple | 27 + CNN | Hungarian | Yes (2 models) | 90.10% |
| Ensemble Advanced | 37 | Hungarian | Yes + Rules | 89.58% |
| CNN Full | 166 | Hungarian | Yes (3 models) | 90.10% |

---

## Best Model: Ensemble CatBoost + XGBoost (91.67%)
- **Why best:** Simple ensemble of two complementary gradient boosting models
- **Key:** Hungarian algorithm for optimal image matching + threshold tuning
- **Features:** 27 well-engineered features (metadata + CLIP similarities)

---

## Key Differences: CNN Simple vs Ensemble Advanced vs CNN Full

### CNN Simple (90.10%)
**Approach:** CNN extracts features from embeddings → combines with metadata → gradient boosting
- **CNN Architecture:** 
  - Simple MLP encoder (512→256→128) processes each embedding
  - Average pooling to combine multiple images
  - PairCNN concatenates features from A & B, then compares
- **Feature Pipeline:**
  - CNN features (64 dim) + Metadata (27) + Hungarian similarities (11) = ~102 features
- **Models:** CatBoost + XGBoost ensemble
- **Key:** Lightweight CNN, focuses on learning comparison patterns

### Ensemble Advanced (89.58%)
**Approach:** More metadata features + business rules post-processing (NO CNN)
- **No CNN:** Uses only traditional features
- **Feature Pipeline:**
  - 37 enriched metadata features (27 baseline + 10 new: floor_diff, build_year_diff, same_energy_class, etc.)
  - Same 11 Hungarian similarities
  - Total: 48 features
- **Models:** CatBoost + XGBoost
- **Post-processing:** Business rules applied AFTER predictions to correct errors
  - Different region → force None
  - Khouloud's rule: Same price+postal+sqm → same_house if same agency, duplicate if different
- **Key:** Rule-based corrections, no deep learning

### CNN Full (90.10%)
**Approach:** Deep CNN extracts rich features → combines everything → 3-model ensemble
- **CNN Architecture:**
  - Conv1D layers (4 layers, 256 filters) process embeddings as sequences
  - GlobalAvgPool + Deep MLP (256→512→256→128)
  - CNNPairFeatureExtractor: Encodes A & B, then combines (diff, prod, abs_diff, sum, cosine_sim)
- **Feature Pipeline:**
  - CNN features (128 dim) + Metadata (27) + Hungarian similarities (11) = 166 features
- **Models:** 
  - CatBoost on 166 features
  - XGBoost on 166 features
  - CNN-only XGBoost (for comparison)
- **Ensemble:** Weighted combination of all 3 models
- **Key:** Most complex, deepest CNN, largest feature space

### Summary Table

| Model | CNN? | Features | Post-processing | Ensemble | Accuracy |
|-------|------|----------|-----------------|----------|----------|
| CNN Simple | Yes (MLP) | ~102 | No | 2 models | 90.10% |
| Ensemble Advanced | No | 48 | Yes (Rules) | 2 models | 89.58% |
| CNN Full | Yes (Conv1D) | 166 | No | 3 models | 90.10% |

**Why CNN Simple = CNN Full accuracy?**
- CNN Simple's lightweight approach is sufficient
- CNN Full's extra complexity doesn't help (overfitting or redundant features)
- Both benefit from Hungarian algorithm + metadata

**Why Ensemble Advanced is lower?**
- Business rules applied post-hoc may conflict with learned patterns
- More features (37) but many have low coverage (floor, build_year, etc.)
- Rules are too rigid compared to learned patterns

---

## Detailed Architectures

### 3. CNN Simple Architecture

```python
# SimpleCNN: Processes embeddings per listing
class SimpleCNN(nn.Module):
    encoder = Sequential(
        Linear(512, 256),      # Embedding encoding
        BatchNorm1d(256),
        ReLU(),
        Dropout(0.2),
        Linear(256, 128),      # Feature extraction
        BatchNorm1d(128),
        ReLU()
    )
    # Average pooling across images
    
# PairCNN: Compares two listings
class PairCNN(nn.Module):
    cnn = SimpleCNN()  # Process A and B separately
    comparison = Sequential(
        Linear(256, 128),      # Concatenate [features_a, features_b]
        BatchNorm1d(128),
        ReLU(),
        Dropout(0.3),
        Linear(128, 64)        # Final comparison features
    )
```

**Flow:**
1. Embeddings A (B, N_a, 512) → SimpleCNN → (B, 128)
2. Embeddings B (B, N_b, 512) → SimpleCNN → (B, 128)
3. Concatenate [A, B] → (B, 256) → comparison → (B, 64)
4. Combine: CNN features (64) + metadata (27) + Hungarian (11) = ~102
5. CatBoost + XGBoost → Ensemble

---

### 4. Ensemble Advanced Architecture

```python
# Feature Extraction (NO CNN)
def extract_enriched_features():
    # 27 baseline features (metadata + CLIP similarities)
    # + 10 new features:
    features = {
        'floor_diff': abs(floor_a - floor_b),
        'build_year_diff': abs(build_year_a - build_year_b),
        'same_energy_class': 1 if energy_a == energy_b else 0,
        'same_has_elevator': 1 if elevator_a == elevator_b else 0,
        'same_has_balcony': 1 if balcony_a == balcony_b else 0,
        'same_has_parking': 1 if parking_a == parking_b else 0,
        # ... etc
    }
    return features  # 37 total metadata + 11 CLIP = 48

# Post-processing Business Rules
def apply_business_rules_post_processing(pred_label, listing_a, listing_b):
    # Rule 1: Different region → None
    if city_a != city_b and postal_a != postal_b:
        return 'none'
    
    # Rule 2: Khouloud's rule
    if same_price and same_postal and similar_sqm:
        if same_agency:
            return 'same_house'
        else:
            return 'duplicate'
    
    # Rule 3: Same address + different floor → same_house
    if same_address and floor_a != floor_b:
        return 'same_house'
    
    return pred_label  # Keep original prediction
```

**Flow:**
1. Extract 48 features (37 metadata + 11 CLIP)
2. CatBoost → probabilities
3. XGBoost → probabilities
4. Ensemble (weighted average) → final probabilities
5. **Post-processing:** Apply business rules to correct predictions
6. Final prediction

---

### 5. CNN Full Architecture

```python
# CNNFeatureExtractor: Deep Conv1D network
class CNNFeatureExtractor(nn.Module):
    conv_layers = Sequential(
        # 4 Conv1D layers (512→256→256→256→256)
        Conv1d(512, 256, kernel=3, padding=1),
        BatchNorm1d(256), ReLU(), Dropout(0.2),
        # ... 3 more layers
    )
    global_pool = AdaptiveAvgPool1d(1)
    feature_extractor = Sequential(
        Linear(256, 512),
        BatchNorm1d(512), ReLU(), Dropout(0.3),
        Linear(512, 256),
        BatchNorm1d(256), ReLU(), Dropout(0.2),
        Linear(256, 128)  # Final CNN features
    )

# CNNPairFeatureExtractor: Rich comparison
class CNNPairFeatureExtractor(nn.Module):
    encoder = CNNFeatureExtractor()
    
    def forward(a_images, b_images):
        emb_a = encoder(a_images)  # (B, 128)
        emb_b = encoder(b_images)  # (B, 128)
        
        # Rich comparison features
        diff = emb_a - emb_b           # (B, 128)
        prod = emb_a * emb_b           # (B, 128)
        abs_diff = abs(diff)           # (B, 128)
        sum_emb = emb_a + emb_b        # (B, 128)
        cosine_sim = cosine(emb_a, emb_b)  # (B, 128)
        
        combined = concat([diff, prod, abs_diff, sum_emb, cosine_sim])  # (B, 640)
        final = comparison_mlp(combined)  # (B, 128)
        return final
```

**Flow:**
1. Embeddings A (B, N, 512) → CNNFeatureExtractor → (B, 128)
2. Embeddings B (B, N, 512) → CNNFeatureExtractor → (B, 128)
3. Rich comparison (diff, prod, abs, sum, cosine) → (B, 640) → MLP → (B, 128)
4. Combine: CNN features (128) + metadata (27) + Hungarian (11) = 166
5. CatBoost on 166 features → probabilities
6. XGBoost on 166 features → probabilities
7. CNN-only XGBoost on 166 features → probabilities
8. Ensemble (weighted combination of 3 models) → final prediction

---

## Architecture Comparison

| Aspect | CNN Simple | Ensemble Advanced | CNN Full |
|--------|------------|-------------------|----------|
| **CNN Type** | MLP (2 layers) | None | Conv1D (4 layers) |
| **CNN Depth** | Shallow | N/A | Deep |
| **Feature Extraction** | Simple encoding | Manual features | Rich Conv1D |
| **Total Features** | ~102 | 48 | 166 |
| **Post-processing** | No | Yes (Rules) | No |
| **Ensemble Size** | 2 models | 2 models | 3 models |
| **Complexity** | Low | Medium | High |
| **Training Time** | Fast | Fast | Slow |
| **Accuracy** | 90.10% | 89.58% | 90.10% |

**Conclusion:** CNN Simple achieves same accuracy as CNN Full with less complexity, suggesting the lightweight approach is sufficient for this task.
