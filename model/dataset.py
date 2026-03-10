# dataset.py
# Custom dataset for brain tumor MRI images

import json
from pathlib import Path
from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms

class BrainTumorDataset(Dataset):
    def __init__(self, data_list, transform=None):
        # data_list: list of {"path": ..., "label": ...}
        self.data = data_list
        self.transform = transform

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]

        # Load image
        img_path = item["path"]
        image = Image.open(img_path).convert("RGB")

        # Apply transforms
        if self.transform:
            image = self.transform(image)

        label = item["label"]

        return image, label

def get_transforms(split="train"):
    # Define transforms for train and val/test
    if split == "train":
        transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(10),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                               std=[0.229, 0.224, 0.225])
        ])
    else:
        transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                               std=[0.229, 0.224, 0.225])
        ])

    return transform

def load_split_data(split_file, split_name):
    # Load data from splits.json
    with open(split_file, 'r') as f:
        splits = json.load(f)

    return splits[split_name]
