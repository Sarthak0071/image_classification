# train.py
# Train ResNet-18 for brain tumor classification

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import timm
from tqdm import tqdm
import json
from pathlib import Path

from dataset import BrainTumorDataset, get_transforms, load_split_data

# Configuration
CONFIG = {
    "model_name": "resnet18",
    "pretrained": True,
    "num_classes": 2,
    "batch_size": 32,
    "learning_rate": 0.001,
    "epochs": 5,
    "device": "cuda" if torch.cuda.is_available() else "cpu",
    "split_file": "splits.json",
    "save_dir": "../models"
}

def create_model():
    # Create ResNet-18 from timm
    model = timm.create_model(
        CONFIG["model_name"],
        pretrained=CONFIG["pretrained"],
        num_classes=CONFIG["num_classes"]
    )
    # Freeze all layers
    for param in model.parameters():
        param.requires_grad = False
    # Unfreeze head only
    for param in model.fc.parameters():
        param.requires_grad = True
    return model

def train_one_epoch(model, dataloader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in tqdm(dataloader, desc="Training"):
        images = images.to(device)
        labels = labels.to(device)

        # Forward pass
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)

        # Backward pass
        loss.backward()
        optimizer.step()

        # Statistics
        running_loss += loss.item()
        _, predicted = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

    epoch_loss = running_loss / len(dataloader)
    epoch_acc = 100 * correct / total

    return epoch_loss, epoch_acc

def validate(model, dataloader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in tqdm(dataloader, desc="Validation"):
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            running_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    val_loss = running_loss / len(dataloader)
    val_acc = 100 * correct / total

    return val_loss, val_acc

def main():
    print("=" * 50)
    print("Brain Tumor Classification - Training")
    print("=" * 50)
    print(f"Device: {CONFIG['device']}")
    print(f"Model: {CONFIG['model_name']}")
    print(f"Batch size: {CONFIG['batch_size']}")
    print(f"Epochs: {CONFIG['epochs']}")
    print("=" * 50)

    # Load data
    train_data = load_split_data(CONFIG["split_file"], "train")
    val_data = load_split_data(CONFIG["split_file"], "val")

    print(f"\nTrain samples: {len(train_data)}")
    print(f"Val samples: {len(val_data)}")

    # Create datasets
    train_dataset = BrainTumorDataset(train_data, get_transforms("train"))
    val_dataset = BrainTumorDataset(val_data, get_transforms("val"))

    # Create dataloaders
    train_loader = DataLoader(train_dataset, batch_size=CONFIG["batch_size"],
                             shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=CONFIG["batch_size"],
                           shuffle=False, num_workers=0)

    # Create model (backbone frozen, head trainable)
    model = create_model()
    model = model.to(CONFIG["device"])

    # Loss and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()),
                           lr=CONFIG["learning_rate"])

    # Training loop
    best_val_acc = 0.0

    for epoch in range(CONFIG["epochs"]):
        print(f"\nEpoch {epoch+1}/{CONFIG['epochs']}")
        print("-" * 50)

        # Unfreeze last residual block (layer4) at epoch 4
        if epoch == 3:
            for name, param in model.named_parameters():
                if "layer4" in name:
                    param.requires_grad = True
            # Rebuild optimizer to include newly unfrozen params
            optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()),
                                   lr=CONFIG["learning_rate"] * 0.1)  # Lower LR for fine-tuning
            print("Unfroze layer4 — fine-tuning with LR=0.0001")

        # Train
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, CONFIG["device"])
        print(f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")

        # Validate
        val_loss, val_acc = validate(model, val_loader, criterion, CONFIG["device"])
        print(f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}%")

        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            save_path = Path(CONFIG["save_dir"]) / "model_v0.1.0.pt"
            save_path.parent.mkdir(exist_ok=True)
            torch.save(model.state_dict(), save_path)
            print(f"Model saved! Val Acc: {val_acc:.2f}%")

    print("\n" + "=" * 50)
    print(f"Training complete! Best Val Acc: {best_val_acc:.2f}%")
    print("=" * 50)

if __name__ == "__main__":
    main()