"""Training pipeline for modulation classification models.

Supports:
- Standard training with Adam + cosine annealing
- Early stopping with patience
- Per-class accuracy tracking
- SNR-aware training (train on mixed SNR levels)
- Checkpoint save/load
"""

import torch
import torch.nn as nn
import numpy as np
from pathlib import Path
from typing import Optional, Dict, List
from dataclasses import dataclass, field
from torch.utils.data import DataLoader

from .model import build_model
from .dataset import MODULATION_NAMES


@dataclass
class TrainingHistory:
    """Track training metrics over epochs."""
    train_loss: List[float] = field(default_factory=list)
    val_loss: List[float] = field(default_factory=list)
    val_accuracy: List[float] = field(default_factory=list)
    learning_rates: List[float] = field(default_factory=list)
    per_class_accuracy: List[Dict[str, float]] = field(default_factory=list)


def train_one_epoch(
    model: nn.Module,
    train_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
) -> float:
    """Train model for one epoch.

    Args:
        model: The model to train.
        train_loader: Training data loader.
        optimizer: Optimizer instance.
        criterion: Loss function.
        device: Device to run on.

    Returns:
        Average training loss for the epoch.
    """
    model.train()
    total_loss = 0.0
    num_batches = 0

    for signals, labels, _ in train_loader:
        signals, labels = signals.to(device), labels.to(device)

        optimizer.zero_grad()
        logits = model(signals)
        loss = criterion(logits, labels)
        loss.backward()

        # Gradient clipping for LSTM stability
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        optimizer.step()
        total_loss += loss.item()
        num_batches += 1

    return total_loss / max(num_batches, 1)


@torch.no_grad()
def validate(
    model: nn.Module,
    val_loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    num_classes: int = 11,
) -> Dict:
    """Validate model on held-out data.

    Computes loss, overall accuracy, and per-class accuracy.

    Args:
        model: The model to evaluate.
        val_loader: Validation data loader.
        criterion: Loss function.
        device: Device.
        num_classes: Number of classes.

    Returns:
        Dict with val_loss, accuracy, per_class_accuracy.
    """
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    class_correct = np.zeros(num_classes)
    class_total = np.zeros(num_classes)

    for signals, labels, _ in val_loader:
        signals, labels = signals.to(device), labels.to(device)

        logits = model(signals)
        loss = criterion(logits, labels)
        total_loss += loss.item()

        preds = logits.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

        # Per-class accuracy
        for c in range(num_classes):
            mask = labels == c
            class_correct[c] += (preds[mask] == c).sum().item()
            class_total[c] += mask.sum().item()

    # Compute per-class accuracy
    per_class_acc = {}
    for c in range(num_classes):
        if class_total[c] > 0:
            name = MODULATION_NAMES[c] if c < len(MODULATION_NAMES) else f"Class_{c}"
            per_class_acc[name] = class_correct[c] / class_total[c]

    return {
        "val_loss": total_loss / max(len(val_loader), 1),
        "accuracy": correct / max(total, 1),
        "per_class_accuracy": per_class_acc,
    }


class EarlyStopping:
    """Stop training when validation loss stops improving.

    Args:
        patience: Number of epochs to wait before stopping.
        min_delta: Minimum change to qualify as improvement.
    """

    def __init__(self, patience: int = 10, min_delta: float = 1e-4):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = float("inf")
        self.should_stop = False

    def __call__(self, val_loss: float) -> bool:
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True
        return self.should_stop


def train(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    num_epochs: int = 50,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    patience: int = 10,
    device: Optional[torch.device] = None,
    save_path: str = "runs/best.pt",
    num_classes: int = 11,
) -> TrainingHistory:
    """Full training loop with scheduling and early stopping.

    Args:
        model: Model to train.
        train_loader: Training data.
        val_loader: Validation data.
        num_epochs: Maximum epochs.
        lr: Initial learning rate.
        weight_decay: L2 regularization.
        patience: Early stopping patience.
        device: Device to train on.
        save_path: Path to save best model.
        num_classes: Number of classes.

    Returns:
        TrainingHistory with all tracked metrics.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)
    early_stop = EarlyStopping(patience=patience)
    history = TrainingHistory()

    best_val_acc = 0.0
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(num_epochs):
        # Train
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device)

        # Validate
        val_metrics = validate(model, val_loader, criterion, device, num_classes)
        scheduler.step()

        # Log
        current_lr = scheduler.get_last_lr()[0]
        history.train_loss.append(train_loss)
        history.val_loss.append(val_metrics["val_loss"])
        history.val_accuracy.append(val_metrics["accuracy"])
        history.learning_rates.append(current_lr)
        history.per_class_accuracy.append(val_metrics["per_class_accuracy"])

        print(
            f"Epoch {epoch+1:3d}/{num_epochs} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_metrics['val_loss']:.4f} | "
            f"Val Acc: {val_metrics['accuracy']:.4f} | "
            f"LR: {current_lr:.6f}"
        )

        # Save best model
        if val_metrics["accuracy"] > best_val_acc:
            best_val_acc = val_metrics["accuracy"]
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_accuracy": best_val_acc,
                "val_loss": val_metrics["val_loss"],
            }, save_path)
            print(f"  -> Saved best model (acc: {best_val_acc:.4f})")

        # Early stopping
        if early_stop(val_metrics["val_loss"]):
            print(f"\nEarly stopping at epoch {epoch+1}")
            break

    print(f"\nTraining complete. Best validation accuracy: {best_val_acc:.4f}")
    return history


def load_checkpoint(
    model: nn.Module,
    checkpoint_path: str,
    device: Optional[torch.device] = None,
) -> nn.Module:
    """Load model weights from checkpoint.

    Args:
        model: Model instance to load weights into.
        checkpoint_path: Path to checkpoint file.
        device: Device to load onto.

    Returns:
        Model with loaded weights.
    """
    if device is None:
        device = torch.device("cpu")

    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)

    if "val_accuracy" in checkpoint:
        print(f"Loaded checkpoint (epoch {checkpoint.get('epoch', '?')}, "
              f"val_acc: {checkpoint['val_accuracy']:.4f})")
    return model
