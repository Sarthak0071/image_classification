# explore_data.py
# Step 1: Count images in each class

import os
from pathlib import Path

# Define data paths - go up one level from model/ folder
data_root = Path("../data/Brain Tumor MRI images")
healthy_dir = data_root / "Healthy"
tumor_dir = data_root / "Tumor"

# Count images in each folder
healthy_files = list(healthy_dir.glob("*.*"))
tumor_files = list(tumor_dir.glob("*.*"))

healthy_count = len(healthy_files)
tumor_count = len(tumor_files)
total = healthy_count + tumor_count

# Print results
print("Data Exploration")
print(f"Healthy samples: {healthy_count}")
print(f"Tumor samples: {tumor_count}")
print(f"Total samples: {total}")

if total > 0:
    print(f"\nClass balance:")
    print(f"  Healthy: {healthy_count/total*100:.1f}%")
    print(f"  Tumor: {tumor_count/total*100:.1f}%")
else:
    print("\nERROR: No images found. Check data path.")
