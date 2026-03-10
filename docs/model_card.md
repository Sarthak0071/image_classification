# Model Card: Brain Tumor MRI Classifier

## Model Details

**Model Name:** Brain Tumor MRI Classifier

**Version:** v0.1.0

**Date:** March 10, 2026

**Model Type:** Image Classification (Binary)

**Architecture:** ResNet-18

**Framework:** PyTorch 2.1.0 + timm 0.9.12

**License:** Research Prototype (Not for Clinical Use)

**Developers:** AI Vision Prototype Team

**Contact:** Development Team

## Intended Use

**Primary Use Case:** Research demonstration of transfer learning for medical image classification.

**Intended Users:** Researchers, ML engineers, educational purposes.

**Out-of-Scope Uses:**
- Clinical diagnosis or treatment decisions
- Autonomous medical decision-making
- Use without human expert oversight
- Deployment without regulatory approval
- Use on imaging modalities other than MRI

## Training Data

**Dataset:** Kaggle - Brain Tumor Multimodal Image (CT and MRI)

**Data Size:** 5000 MRI images

**Class Distribution:**
- Healthy: 2000 images (40%)
- Tumor: 3000 images (60%)

**Train/Val/Test Split:** 70% / 15% / 15% (stratified)

**Preprocessing:**
- Resize to 224x224
- Normalization (ImageNet mean/std)
- Training augmentation: horizontal flip, rotation ±10°

**Known Issues:**
- 374 duplicate image groups (approx. 7.5%)
- Single source dataset
- Unknown demographic distribution
- Unknown scanner types/protocols

## Model Architecture

**Base Model:** ResNet-18 pretrained on ImageNet

**Input:** RGB image, 224x224 pixels

**Output:** 2-class softmax (healthy, tumor)

**Parameters:** Approximately 11.7M

**Fine-tuning:** Full model (all layers trainable)

## Performance

**Evaluation Dataset:** 750 held-out test images

**Metrics:**

| Metric | Value |
|--------|-------|
| Accuracy | 98.93% |
| ROC-AUC | 99.97% |
| F1 Score | 99.11% |
| Precision | 99.33% |
| Recall (Sensitivity) | 98.89% |
| Specificity | 99.00% |

**Confusion Matrix:**

```
True Negatives:  297
False Positives: 3
False Negatives: 5
True Positives:  445
```

**Error Rate:** 1.07% (8 errors out of 750 test samples)

## Limitations

1. **Single Dataset:** No external validation or cross-dataset evaluation.

2. **Duplicate Images:** Training data contains duplicates, potentially inflating metrics.

3. **Modality Constraint:** Trained exclusively on MRI. Not validated on CT or other modalities.

4. **No Calibration:** Predicted probabilities not calibrated. Confidence thresholds are heuristic.

5. **Binary Classification:** Does not distinguish tumor subtypes.

6. **Small Test Set:** 750 test images may not represent full real-world distribution.

7. **Unknown Biases:** Demographic, scanner, and protocol distributions unknown.

8. **No Explainability:** Model decisions are not interpretable without additional techniques (e.g., Grad-CAM).

## Ethical Considerations

**Bias and Fairness:** Dataset demographics unknown. Model may perform differently across patient populations, scanner manufacturers, or imaging protocols.

**Clinical Risk:** Misuse for clinical diagnosis could result in patient harm (missed tumors or unnecessary interventions). Strict disclaimer and human oversight required.

**Data Privacy:** Training data source and patient consent unknown. Production use requires HIPAA/GDPR compliance.

**Transparency:** Model is a black-box classifier. Lack of explainability limits clinical trust and accountability.

## Recommendations

**Safe Use:**
- Use only for research, education, or proof-of-concept demonstrations
- Always include prominent disclaimer: "NOT for clinical use"
- Require human expert review of all predictions
- Implement confidence-based review gating (low confidence → mandatory review)

**Production Requirements:**
- External validation on multiple independent datasets
- Regulatory approval (e.g., FDA 510(k))
- Bias audit across demographic groups
- Explainability features (Grad-CAM or equivalent)
- Continuous monitoring for distribution drift
- Incident reporting and model update protocols

## Version History

**v0.1.0 (March 10, 2026):**
- Initial prototype
- ResNet-18 trained on Kaggle brain tumor dataset
- 5 epochs, Adam optimizer, learning rate 0.001
- Test accuracy: 98.93%, ROC-AUC: 99.97%

## References

**Dataset:**
Kaggle - Brain Tumor Multimodal Image (CT and MRI)

**Model Architecture:**
He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep residual learning for image recognition. CVPR.

**Framework:**
- PyTorch: https://pytorch.org
- timm: https://github.com/huggingface/pytorch-image-models

## Maintenance and Updates

**Monitoring:** Not deployed in production. No monitoring in place.

**Update Frequency:** None. This is a static research prototype.

**Contact for Issues:** Development team.

## Disclaimer

This model is a research prototype and is NOT approved for clinical use. Outputs are NOT medical diagnoses. Always consult a qualified medical professional for health decisions. The developers assume no liability for misuse or clinical application of this model.
