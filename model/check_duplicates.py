# check_duplicates.py
# Check for duplicate images using file hashing

import hashlib
from pathlib import Path
from collections import defaultdict

# Define data paths
data_root = Path("../data/Brain Tumor MRI images")
healthy_dir = data_root / "Healthy"
tumor_dir = data_root / "Tumor"

def hash_file(file_path):
    # Hash file content using MD5
    hasher = hashlib.md5()
    with open(file_path, 'rb') as f:
        hasher.update(f.read())
    return hasher.hexdigest()

# Collect all image paths
all_images = []
all_images.extend(list(healthy_dir.glob("*.*")))
all_images.extend(list(tumor_dir.glob("*.*")))

print(f"Scanning {len(all_images)} images for duplicates...")
print("-" * 40)

# Hash all files
hash_to_files = defaultdict(list)

for img_path in all_images:
    file_hash = hash_file(img_path)
    hash_to_files[file_hash].append(str(img_path))

# Find duplicates
duplicates = {h: files for h, files in hash_to_files.items() if len(files) > 1}

# Print results
if duplicates:
    print(f"Found {len(duplicates)} duplicate groups:")
    for file_hash, file_list in duplicates.items():
        print(f"\nHash: {file_hash}")
        for f in file_list:
            print(f"  - {f}")
else:
    print("No duplicates found.")

print("-" * 40)
print(f"Total unique images: {len(hash_to_files)}")
