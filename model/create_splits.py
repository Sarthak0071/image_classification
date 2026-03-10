# create_splits.py
# Create stratified train/val/test splits and save to JSON

import json
from pathlib import Path
from sklearn.model_selection import train_test_split

# Define data paths
data_root = Path("../data/Brain Tumor MRI images")
healthy_dir = data_root / "Healthy"
tumor_dir = data_root / "Tumor"

# Collect all image paths with labels
data = []

# Add healthy images (label = 0)
for img_path in healthy_dir.glob("*.*"):
    data.append({"path": str(img_path), "label": 0})

# Add tumor images (label = 1)
for img_path in tumor_dir.glob("*.*"):
    data.append({"path": str(img_path), "label": 1})

print(f"Total samples collected: {len(data)}")

# Extract paths and labels
paths = [d["path"] for d in data]
labels = [d["label"] for d in data]

# First split: 70% train, 30% temp (val+test)
train_paths, temp_paths, train_labels, temp_labels = train_test_split(
    paths, labels, test_size=0.30, stratify=labels, random_state=42
)

# Second split: 50% val, 50% test from temp (15% each of total)
val_paths, test_paths, val_labels, test_labels = train_test_split(
    temp_paths, temp_labels, test_size=0.50, stratify=temp_labels, random_state=42
)

# Create split dictionary
splits = {
    "train": [{"path": p, "label": l} for p, l in zip(train_paths, train_labels)],
    "val": [{"path": p, "label": l} for p, l in zip(val_paths, val_labels)],
    "test": [{"path": p, "label": l} for p, l in zip(test_paths, test_labels)]
}

# Save to JSON
output_file = Path("splits.json")
with open(output_file, "w") as f:
    json.dump(splits, f, indent=2)

# Print summary
print("-" * 40)
print("Split Summary:")
print(f"Train: {len(train_paths)} samples")
print(f"Val: {len(val_paths)} samples")
print(f"Test: {len(test_paths)} samples")
print(f"\nSaved to: {output_file}")
