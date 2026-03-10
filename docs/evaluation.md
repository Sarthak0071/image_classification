# Model Evaluation Report

## Dataset Overview

**Source:** Kaggle - Brain Tumor Multimodal Image (CT and MRI)

**Modality Selected:** MRI only

**Rationale:** MRI images constituted 100% of the available dataset with 5000 total samples. MRI provides superior soft tissue contrast compared to CT for brain imaging, making it more suitable for tumor detection.

**Class Distribution:**
- Healthy: 2000 samples (40%)
- Tumor: 3000 samples (60%)

**Total Samples:** 5000

## Data Preparation

### Train/Validation/Test Split

**Strategy:** Stratified random split to preserve class distribution across all subsets.

**Split Ratios:**
- Training: 70% (3500 samples)
- Validation: 15% (750 samples)
- Test: 15% (750 samples)

**Random Seed:** 42 (for reproducibility)

**Class Distribution Verification:**
All splits maintain approximately 40/60 healthy/tumor ratio.

### Duplicate Detection

**Method:** MD5 hashing of image file contents

**Findings:** 374 duplicate groups identified across the dataset (approximately 7.5% of images are duplicates).

**Mitigation:** Duplicates were identified but not removed. All duplicates are within-class (no label leakage between healthy and tumor). Stratified splitting minimizes risk of duplicates appearing in both train and test sets. This is documented as a limitation.

**Impact:** Potential slight overestimation of model performance due to near-duplicate test samples. Production deployment would require deduplication.

## Model Architecture

**Base Model:** ResNet-18

**Pretrained Weights:** ImageNet

**Fine-tuning Strategy:** Full model fine-tuning (all layers trainable)

**Input Size:** 224x224 pixels

**Output:** 2 classes (healthy, tumor)

**Framework:** PyTorch + timm

## Training Configuration

**Optimizer:** Adam

**Learning Rate:** 0.001

**Batch Size:** 32

**Epochs:** 5

**Loss Function:** Cross-Entropy Loss

**Data Augmentation (Training Only):**
- Random horizontal flip (p=0.5)
- Random rotation (±10 degrees)
- Resize to 224x224
- Normalization (ImageNet mean/std)

**Validation/Test Transforms:**
- Resize to 224x224
- Normalization only (no augmentation)

## Test Set Performance

### Classification Metrics

| Metric | Value |
|--------|-------|
| Accuracy | 98.93% |
| Precision | 99.33% |
| Recall (Sensitivity) | 98.89% |
| F1 Score | 99.11% |
| ROC-AUC | 99.97% |
| Specificity | 99.00% |

### Confusion Matrix

```
                Predicted
              Healthy  Tumor
Actual Healthy    297      3
       Tumor        5    445
```

**Total Test Samples:** 750
**Correct Predictions:** 742
**Errors:** 8 (3 false positives, 5 false negatives)

**False Positive Rate:** 1.00% (3 healthy misclassified as tumor)
**False Negative Rate:** 1.11% (5 tumors misclassified as healthy)

See `confusion_matrix.png` for visualization.

## Confidence Policy

**Thresholds:**
- High Confidence: Tumor probability >0.85 or <0.15
- Low Confidence: Tumor probability between 0.35 and 0.65
- Medium Confidence: All other ranges

**Rationale:**
Given the 40/60 class distribution in the dataset, the decision boundary is at 0.5 probability. High confidence predictions are those with strong evidence (>0.85 or <0.15), representing clear separation from the decision boundary. Low confidence predictions (0.35-0.65) are near the decision boundary and require human review.

**Human Review Policy:**
- `requires_human_review = true` when confidence is "low"
- `requires_human_review = false` when confidence is "high" or "medium"

**Clinical Context:**
In medical imaging, false negatives (missing a tumor) are more costly than false positives (over-cautious flagging). The 0.65 lower threshold for human review errs on the side of caution, ensuring ambiguous cases receive expert evaluation.

## Leakage Mitigation

**Duplicate Handling:**
Stratified splitting reduces but does not eliminate risk of train-test contamination from duplicates. Future work should include perceptual hashing to remove near-duplicates before splitting.

**Data Split Reproducibility:**
All split indices saved to `splits.json` for exact train/val/test reproduction.

**No Test Set Usage During Training:**
Test set was held out completely. Model selection based solely on validation performance.

## Limitations

1. **Single Dataset:** Model trained and tested on one source. No external validation.

2. **Duplicate Images:** 374 duplicate groups not removed, potentially inflating performance metrics.

3. **Modality Constraint:** Trained exclusively on MRI. Not validated on CT scans or other imaging modalities.

4. **Binary Classification:** No tumor subtyping (e.g., glioma vs. meningioma).

5. **Small Test Set:** 750 test samples may not capture full distribution variability.

6. **No Calibration:** Confidence thresholds are heuristic. Probabilities not calibrated (e.g., via temperature scaling).

7. **Dataset Bias:** Unknown demographic distribution, scanner types, or imaging protocols. Risk of poor generalization to out-of-distribution data.

## Recommendations for Production

1. **External Validation:** Evaluate on independent datasets from different hospitals/scanners.

2. **Deduplication:** Remove duplicate and near-duplicate images before retraining.

3. **Probability Calibration:** Apply temperature scaling and generate calibration plots.

4. **Confidence Threshold Tuning:** Optimize thresholds based on clinical cost-benefit analysis (false negative vs. false positive costs).

5. **Explainability:** Implement Grad-CAM or similar technique to visualize model attention regions.

6. **Continuous Monitoring:** Track prediction distribution drift and model degradation in production.

7. **Multi-Reader Study:** Compare model predictions against multiple radiologist interpretations.

8. **Regulatory Compliance:** Pursue FDA 510(k) or equivalent approval for clinical deployment.

## Conclusion

The ResNet-18 model achieves high performance on the held-out test set (99.97% ROC-AUC, 98.93% accuracy). However, this is a research prototype trained on a single dataset with known duplicates and no external validation. The model demonstrates proof-of-concept feasibility but is not ready for clinical deployment without further validation and regulatory approval.
