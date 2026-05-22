"""Comprehensive evaluation for modulation classification.

Provides per-SNR accuracy, confusion matrices, ROC curves,
and accuracy-vs-SNR plots — the standard evaluation protocol
for modulation recognition research.
"""

import numpy as np
import torch
import torch.nn as nn
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc
from sklearn.preprocessing import label_binarize

from .dataset import MODULATION_NAMES, create_snr_dataloaders
from .trainer import validate


@torch.no_grad()
def evaluate_per_snr(
    model: nn.Module,
    signals: np.ndarray,
    labels: np.ndarray,
    snrs: np.ndarray,
    snr_levels: List[float] = [0, 5, 10, 15, 20],
    device: Optional[torch.device] = None,
) -> Dict[float, Dict]:
    """Evaluate model accuracy at each SNR level.

    The standard evaluation protocol: train on mixed SNR,
    then report accuracy separately for each SNR.

    Args:
        model: Trained model.
        signals: Signal array (N, 2, L).
        labels: Label array (N,).
        snrs: SNR array (N,).
        snr_levels: SNR levels to evaluate at.
        device: Device.

    Returns:
        Dict mapping SNR → {accuracy, per_class_accuracy, num_samples}.
    """
    if device is None:
        device = torch.device("cpu")
    model.eval()

    snr_loaders = create_snr_dataloaders(signals, labels, snrs, snr_levels=snr_levels)
    results = {}

    criterion = nn.CrossEntropyLoss()

    for snr_level, loader in snr_loaders.items():
        metrics = validate(model, loader, criterion, device, num_classes=11)
        results[snr_level] = {
            "accuracy": metrics["accuracy"],
            "per_class_accuracy": metrics["per_class_accuracy"],
            "num_samples": len(loader.dataset),
        }
        print(f"SNR = {snr_level:5.0f} dB | Accuracy: {metrics['accuracy']:.4f} | Samples: {len(loader.dataset)}")

    return results


@torch.no_grad()
def get_predictions(
    model: nn.Module,
    data_loader: torch.utils.data.DataLoader,
    device: Optional[torch.device] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Collect all predictions from a data loader.

    Args:
        model: Trained model.
        data_loader: DataLoader to evaluate.
        device: Device.

    Returns:
        Tuple of (true_labels, predicted_labels, probabilities).
    """
    if device is None:
        device = torch.device("cpu")
    model.eval()

    all_true = []
    all_pred = []
    all_probs = []

    for signals, labels, _ in data_loader:
        signals = signals.to(device)
        logits = model(signals)
        probs = torch.softmax(logits, dim=1)

        all_true.append(labels.numpy())
        all_pred.append(logits.argmax(dim=1).cpu().numpy())
        all_probs.append(probs.cpu().numpy())

    return (
        np.concatenate(all_true),
        np.concatenate(all_pred),
        np.concatenate(all_probs),
    )


def compute_confusion_matrix(
    true_labels: np.ndarray,
    pred_labels: np.ndarray,
    class_names: Optional[List[str]] = None,
) -> np.ndarray:
    """Compute and optionally display confusion matrix.

    Args:
        true_labels: Ground truth labels.
        pred_labels: Predicted labels.
        class_names: Optional class names for display.

    Returns:
        Confusion matrix array.
    """
    if class_names is None:
        class_names = MODULATION_NAMES

    cm = confusion_matrix(true_labels, pred_labels)
    return cm


def compute_classification_report(
    true_labels: np.ndarray,
    pred_labels: np.ndarray,
    class_names: Optional[List[str]] = None,
) -> str:
    """Generate sklearn classification report.

    Args:
        true_labels: Ground truth.
        pred_labels: Predictions.
        class_names: Class names.

    Returns:
        Formatted classification report string.
    """
    if class_names is None:
        class_names = MODULATION_NAMES

    return classification_report(true_labels, pred_labels, target_names=class_names, digits=4)


def compute_roc_curves(
    true_labels: np.ndarray,
    probabilities: np.ndarray,
    num_classes: int = 11,
) -> Dict[int, Dict]:
    """Compute ROC curve for each class (one-vs-rest).

    Args:
        true_labels: Ground truth labels.
        probabilities: (N, num_classes) predicted probabilities.
        num_classes: Number of classes.

    Returns:
        Dict mapping class_id → {fpr, tpr, auc}.
    """
    y_bin = label_binarize(true_labels, classes=list(range(num_classes)))
    roc_data = {}

    for c in range(num_classes):
        fpr, tpr, _ = roc_curve(y_bin[:, c], probabilities[:, c])
        roc_auc = auc(fpr, tpr)
        roc_data[c] = {"fpr": fpr, "tpr": tpr, "auc": roc_auc}

    return roc_data


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: Optional[List[str]] = None,
    save_path: Optional[str] = None,
):
    """Plot confusion matrix as heatmap.

    Args:
        cm: Confusion matrix array.
        class_names: Class labels.
        save_path: Optional path to save figure.
    """
    import matplotlib.pyplot as plt

    if class_names is None:
        class_names = MODULATION_NAMES

    fig, ax = plt.subplots(figsize=(12, 10))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    ax.figure.colorbar(im, ax=ax)

    ax.set(
        xticks=np.arange(cm.shape[1]),
        yticks=np.arange(cm.shape[0]),
        xticklabels=class_names,
        yticklabels=class_names,
        ylabel="True Label",
        xlabel="Predicted Label",
        title="Confusion Matrix",
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")

    # Annotate cells
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, format(cm[i, j], "d"),
                    ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black")

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


def plot_accuracy_vs_snr(
    snr_results: Dict[float, Dict],
    save_path: Optional[str] = None,
):
    """Plot the classic accuracy vs SNR curve.

    This is the standard plot in modulation recognition papers.

    Args:
        snr_results: Output from evaluate_per_snr().
        save_path: Optional path to save figure.
    """
    import matplotlib.pyplot as plt

    snrs = sorted(snr_results.keys())
    accs = [snr_results[s]["accuracy"] for s in snrs]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(snrs, accs, "b-o", linewidth=2, markersize=8, label="CNN-LSTM")
    ax.set_xlabel("SNR (dB)", fontsize=12)
    ax.set_ylabel("Accuracy", fontsize=12)
    ax.set_title("Modulation Classification Accuracy vs SNR", fontsize=14)
    ax.set_xlim(min(snrs) - 1, max(snrs) + 1)
    ax.set_ylim(0, 1.05)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=11)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


def plot_roc_curves(
    roc_data: Dict[int, Dict],
    class_names: Optional[List[str]] = None,
    save_path: Optional[str] = None,
):
    """Plot per-class ROC curves.

    Args:
        roc_data: Output from compute_roc_curves().
        class_names: Class labels.
        save_path: Optional path to save figure.
    """
    import matplotlib.pyplot as plt

    if class_names is None:
        class_names = MODULATION_NAMES

    fig, ax = plt.subplots(figsize=(10, 8))
    colors = plt.cm.tab10(np.linspace(0, 1, len(roc_data)))

    for c, data in roc_data.items():
        name = class_names[c] if c < len(class_names) else f"Class {c}"
        ax.plot(data["fpr"], data["tpr"], color=colors[c],
                label=f"{name} (AUC={data['auc']:.3f})")

    ax.plot([0, 1], [0, 1], "k--", alpha=0.3)
    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate", fontsize=12)
    ax.set_title("ROC Curves (One-vs-Rest)", fontsize=14)
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


def export_results(results: Dict, filepath: str = "evaluation_results.json"):
    """Export evaluation results to JSON.

    Args:
        results: Evaluation results dict.
        filepath: Output path.
    """
    # Convert numpy arrays to lists for JSON serialization
    def convert(obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, dict):
            return {k: convert(v) for k, v in obj.items()}
        return obj

    serializable = convert(results)
    Path(filepath).write_text(json.dumps(serializable, indent=2))
    print(f"Results exported to {filepath}")
