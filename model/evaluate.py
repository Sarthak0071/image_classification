# evaluate.py
# Evaluate trained model on test set and generate metrics

import torch
import timm
import json
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    roc_auc_score,
    confusion_matrix,
)
import matplotlib.pyplot as plt
import seaborn as sns
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset import BrainTumorDataset, get_transforms, load_split_data

# Configuration
CONFIG = {
    "model_name": "resnet18",
    "num_classes": 2,
    "batch_size": 32,
    "device": "cuda" if torch.cuda.is_available() else "cpu",
    "model_path": "../models/model_v0.1.0.pt",
    "split_file": "splits.json",
    "output_dir": "../docs"
}

def load_model(model_path):
    model = timm.create_model(
        CONFIG["model_name"],
        pretrained=False,
        num_classes=CONFIG["num_classes"]
    )
    model.load_state_dict(torch.load(model_path, map_location=CONFIG["device"]))
    model = model.to(CONFIG["device"])
    model.eval()
    return model

def evaluate_model(model, dataloader, device):
    all_preds = []
    all_labels = []
    all_probs = []

    with torch.no_grad():
        for images, labels in tqdm(dataloader, desc="Evaluating"):
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            probs = torch.softmax(outputs, dim=1)
            _, predicted = torch.max(outputs, 1)

            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())

    return np.array(all_labels), np.array(all_preds), np.array(all_probs)

def calculate_metrics(y_true, y_pred, y_probs):
    accuracy = accuracy_score(y_true, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average='binary')
    roc_auc = roc_auc_score(y_true, y_probs[:, 1])
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()
    sensitivity = tp / (tp + fn)
    specificity = tn / (tn + fp)

    return {
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1),
        "roc_auc": float(roc_auc),
        "sensitivity": float(sensitivity),
        "specificity": float(specificity),
        "confusion_matrix": cm.tolist()
    }

def plot_confusion_matrix(cm, output_path):
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Healthy', 'Tumor'],
                yticklabels=['Healthy', 'Tumor'])
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.title('Confusion Matrix')
    plt.tight_layout()
    plt.savefig(output_path)
    print(f"Confusion matrix saved to {output_path}")

def save_predictions(y_true, y_pred, y_probs, output_path):
    df = pd.DataFrame({
        "true_label": y_true,
        "predicted_label": y_pred,
        "tumor_probability": y_probs[:, 1]
    })
    df.to_csv(output_path, index=False)
    print(f"Predictions saved to {output_path}")

def print_metrics(metrics):
    print("\n" + "=" * 50)
    print("MODEL EVALUATION RESULTS")
    print("=" * 50)
    print(f"Accuracy:     {metrics['accuracy']:.4f}")
    print(f"Precision:    {metrics['precision']:.4f}")
    print(f"Recall:       {metrics['recall']:.4f}")
    print(f"F1 Score:     {metrics['f1_score']:.4f}")
    print(f"ROC-AUC:      {metrics['roc_auc']:.4f}")
    print(f"Sensitivity:  {metrics['sensitivity']:.4f}")
    print(f"Specificity:  {metrics['specificity']:.4f}")
    print("=" * 50)

def main():
    print("=" * 50)
    print("Brain Tumor Classification - Evaluation")
    print("=" * 50)
    print(f"Device: {CONFIG['device']}")
    print(f"Model: {CONFIG['model_path']}")

    # Load test data
    test_data = load_split_data(CONFIG["split_file"], "test")
    print(f"Test samples: {len(test_data)}")

    # Dataset and dataloader
    test_dataset = BrainTumorDataset(test_data, get_transforms("test"))
    test_loader = DataLoader(test_dataset, batch_size=CONFIG["batch_size"],
                            shuffle=False, num_workers=0)

    # Load model
    print("\nLoading model...")
    model = load_model(CONFIG["model_path"])

    # Evaluate
    print("\nRunning evaluation...")
    y_true, y_pred, y_probs = evaluate_model(model, test_loader, CONFIG["device"])

    # Metrics
    print("\nCalculating metrics...")
    metrics = calculate_metrics(y_true, y_pred, y_probs)
    print_metrics(metrics)

    # Save outputs
    output_dir = Path(CONFIG["output_dir"])
    output_dir.mkdir(exist_ok=True)

    with open(output_dir / "test_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"Metrics saved to {output_dir / 'test_metrics.json'}")

    plot_confusion_matrix(
        np.array(metrics["confusion_matrix"]),
        output_dir / "confusion_matrix.png"
    )

    save_predictions(y_true, y_pred, y_probs, output_dir / "test_predictions.csv")

    print("\nEvaluation complete!")

if __name__ == "__main__":
    main()