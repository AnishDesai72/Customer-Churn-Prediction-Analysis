# Model Comparison and Evaluation Report

## Evaluation Strategy
- **Train/Test Split**: 80% / 20% stratified split (`random_state=42`).
- **Cross-Validation**: 5-fold Stratified K-Fold on the training set only (no data leakage).
- **Class Imbalance Handling**: Balanced class weights (`class_weight='balanced'` / `scale_pos_weight`) to prioritize identifying customers likely to churn (Recall & ROC-AUC) rather than optimizing raw accuracy alone.

## Model Performance Comparison

| Model | CV ROC-AUC | CV Recall | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Random Forest | 0.8462 | 0.7358 | 0.7686 | 0.5469 | 0.7487 | 0.6321 | 0.8428 |
| Logistic Regression | 0.8452 | 0.7967 | 0.7331 | 0.4983 | 0.7861 | 0.6100 | 0.8419 |
| XGBoost | 0.8451 | 0.7686 | 0.7516 | 0.5217 | 0.7701 | 0.6220 | 0.8404 |
| Decision Tree | 0.8225 | 0.7893 | 0.7275 | 0.4917 | 0.7914 | 0.6066 | 0.8269 |

## Selected Best Model: **Random Forest**
- **Test ROC-AUC**: `0.8428`
- **Test Recall**: `0.7487`
- **Test F1-Score**: `0.6321`
- **Test Precision**: `0.5469`
- **Test Accuracy**: `0.7686`

## Visualizations
- `reports/figures/roc_curves_comparison.png`
- `reports/figures/confusion_matrices.png`
- `reports/figures/feature_importance.png`
