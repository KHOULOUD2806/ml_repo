# Strategy to Achieve 96% Accuracy

Based on analysis of `ANALYSE_COMPLETE_RESULTATS_ENTRAINEMENT.md`, here are the concrete steps to reach 96% accuracy.

## Current Status

- **Current accuracy**: 83.33% (CatBoost on 1560 pairs)
- **Target accuracy**: 96%
- **Best achieved**: 94.76% (Ensemble on dataset 900p with 971 pairs)

## Key Findings from Analysis

### Best Configuration (94.76% accuracy)

**Dataset 900p (971 pairs):**
- Distribution: duplicate 69.3%, same_house 13.5%, none 17.2%
- CatBoost: 94.24%
- XGBoost: 95.29%
- Ensemble: **94.76%**

**Key differences from current run:**
- Better dataset distribution (13.5% same_house vs 15.0% in current)
- Optimal class weights (2.7x ratio)
- Proper feature extraction (28 features)

## Strategy to Reach 96%

### 1. Use Optimal Dataset (Priority: HIGH)

**Action:** Use dataset 900p or create similar distribution
- Target distribution: ~13.5% same_house, ~69% duplicate, ~17% none
- Current dataset has 15.0% same_house (slightly higher)

**Expected improvement:** +5-10% accuracy (from 83% to 88-93%)

### 2. Fix Class Weights Calculation (Priority: HIGH)

**Current issue:** Ratio is 1.81x instead of 2.7x

**Action:** Adjust `same_house_multiplier` in `train_with_s3.py`
- Current: `same_house_multiplier = 0.12` → ratio 1.81x
- Target: ratio 2.7x
- Calculation: Need to adjust multiplier to achieve 2.7x ratio

**Expected improvement:** +2-3% accuracy

### 3. Implement Stacking with Meta-Learner (Priority: MEDIUM)

**Action:** Add stacking layer after ensemble
- Use probabilities from CatBoost and XGBoost as features
- Train meta-learner (Logistic Regression or LightGBM)
- Stack: Base models → Meta-learner → Final predictions

**Expected improvement:** +1-2% accuracy (from 94.76% to 96%)

**Implementation:**
```python
# After ensemble predictions
meta_features = np.column_stack([
    catboost_proba,  # 3 probabilities
    xgboost_proba,   # 3 probabilities
    ensemble_proba   # 3 probabilities
])  # Total: 9 features

meta_learner = LogisticRegression()
meta_learner.fit(meta_features_train, y_train)
final_predictions = meta_learner.predict(meta_features_test)
```

### 4. Add CNN Features (Priority: MEDIUM)

**Action:** Integrate CNN feature extractor
- Train CNN on CLIP embeddings
- Extract CNN features (64-128 dim)
- Combine: CNN features + metadata (27) + Hungarian (11) = ~102-166 features
- Train ensemble on combined features

**Expected improvement:** +1-2% accuracy

**Note:** CNN Simple achieved 90.10%, CNN Full also 90.10% - Simple is sufficient

### 5. Optimize Hyperparameters (Priority: LOW)

**Action:** Grid search or Bayesian optimization
- CatBoost: depth, learning_rate, max_leaves
- XGBoost: max_depth, learning_rate, n_estimators
- Class weights: Test 2.5x, 2.7x, 3.0x, 3.5x

**Expected improvement:** +0.5-1% accuracy

### 6. Increase Dataset Size (Priority: LOW)

**Action:** Add more labeled pairs
- Extract missing 487 pairs
- Target: 2000+ pairs total
- Focus on same_house pairs (currently 234, target 300+)

**Expected improvement:** +0.5-1% accuracy

## Implementation Priority

### Phase 1: Quick Wins (Target: 90-93% accuracy)
1. ✅ Fix class weights calculation (2.7x ratio)
2. ✅ Use optimal dataset distribution (13.5% same_house)
3. ✅ Ensure proper feature extraction (28 features)

**Expected result:** 90-93% accuracy

### Phase 2: Advanced Techniques (Target: 94-96% accuracy)
1. Implement stacking with meta-learner
2. Add CNN features (optional, if needed)
3. Fine-tune hyperparameters

**Expected result:** 94-96% accuracy

## Current Issues to Fix

### Issue 1: Class Weights Ratio
- **Current:** 1.81x (same_house/duplicate)
- **Target:** 2.7x
- **Fix:** Adjust `same_house_multiplier` calculation

### Issue 2: Dataset Distribution
- **Current:** 15.0% same_house (234/1560)
- **Optimal:** 13.5% same_house
- **Action:** Filter or rebalance dataset

### Issue 3: Feature Count
- **Current:** 28 features (correct)
- **Status:** ✅ OK

## Recommended Next Steps

1. **Immediate (Today):**
   - Fix class weights calculation to achieve 2.7x ratio
   - Verify dataset distribution matches optimal (13.5% same_house)

2. **Short-term (This week):**
   - Implement stacking with meta-learner
   - Test on validation set

3. **Medium-term (Next week):**
   - Add CNN features if stacking alone doesn't reach 96%
   - Optimize hyperparameters with grid search

## Expected Accuracy Progression

| Step | Accuracy | Improvement |
|------|----------|-------------|
| Current | 83.33% | Baseline |
| Fix class weights | 85-88% | +2-5% |
| Optimal dataset | 90-93% | +5-10% |
| + Stacking | 94-96% | +4-6% |
| + CNN (optional) | 95-97% | +1% |
| + Hyperparameter tuning | 96-98% | +1% |

## Code Changes Needed

### 1. Fix Class Weights (train_with_s3.py)

```python
# Current calculation (line ~510)
same_house_multiplier = 0.12  # Results in 1.81x ratio

# Target: 2.7x ratio
# Need to calculate correct multiplier based on label distribution
# Formula: ratio = (base_weight_same_house * multiplier) / base_weight_duplicate
```

### 2. Add Stacking Function

```python
def create_stacked_ensemble(
    catboost_model, xgboost_model, 
    X_train, y_train, X_val, y_val, X_test, y_test
):
    """Create stacked ensemble with meta-learner"""
    # Get base model probabilities
    catboost_proba_train = catboost_model.predict_proba(X_train)
    xgboost_proba_train = xgboost_model.predict_proba(X_train)
    
    # Create meta-features
    meta_features_train = np.column_stack([
        catboost_proba_train,
        xgboost_proba_train
    ])
    
    # Train meta-learner
    from sklearn.linear_model import LogisticRegression
    meta_learner = LogisticRegression(
        multi_class='multinomial',
        solver='lbfgs',
        max_iter=1000
    )
    meta_learner.fit(meta_features_train, y_train)
    
    # Predict on test
    catboost_proba_test = catboost_model.predict_proba(X_test)
    xgboost_proba_test = xgboost_model.predict_proba(X_test)
    meta_features_test = np.column_stack([
        catboost_proba_test,
        xgboost_proba_test
    ])
    
    final_predictions = meta_learner.predict(meta_features_test)
    return final_predictions, meta_learner
```

## Conclusion

To reach 96% accuracy:
1. **Fix class weights** (2.7x ratio) → +2-5%
2. **Use optimal dataset** (13.5% same_house) → +5-10%
3. **Add stacking** → +1-2%
4. **Optional: CNN features** → +1%

**Total expected:** 94-96% accuracy

The key is fixing the class weights and using the optimal dataset distribution first, then adding stacking for the final push to 96%.

