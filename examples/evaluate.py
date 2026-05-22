"""Evaluate trained model: per-SNR accuracy, confusion matrix, ROC curves.

Usage:
    python examples/evaluate.py --model runs/best.pt
"""

import argparse
import sys
import torch
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.dataset import load_dataset, create_dataloaders
from src.model import build_model
from src.trainer import load_checkpoint
from src.evaluate import (
    evaluate_per_snr,
    get_predictions,
    compute_confusion_matrix,
    compute_classification_report,
    compute_roc_curves,
    plot_confusion_matrix,
    plot_accuracy_vs_snr,
    plot_roc_curves,
    export_results,
)


def main():
    parser = argparse.ArgumentParser(description="Evaluate modulation classifier")
    parser.add_argument("--model", type=str, required=True, help="Path to model checkpoint")
    parser.add_argument("--arch", choices=["cnn", "cnn_lstm"], default="cnn_lstm")
    parser.add_argument("--data", type=str, default="data/modulation_dataset.npz")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--output-dir", type=str, default="evaluation")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load data
    signals, labels, snrs = load_dataset(args.data)
    print(f"Loaded {signals.shape[0]} samples")

    # Build and load model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(args.arch, num_classes=11, signal_length=signals.shape[2])
    model = load_checkpoint(model, args.model, device)

    # Per-SNR evaluation
    print("\n=== Per-SNR Accuracy ===")
    snr_results = evaluate_per_snr(model, signals, labels, snrs, device=device)

    # Overall evaluation
    _, val_loader = create_dataloaders(signals, labels, snrs, batch_size=args.batch_size)
    true_labels, pred_labels, probabilities = get_predictions(model, val_loader, device)

    # Classification report
    print("\n=== Classification Report ===")
    report = compute_classification_report(true_labels, pred_labels)
    print(report)

    # Confusion matrix
    cm = compute_confusion_matrix(true_labels, pred_labels)
    plot_confusion_matrix(cm, save_path=str(output_dir / "confusion_matrix.png"))

    # Accuracy vs SNR curve
    plot_accuracy_vs_snr(snr_results, save_path=str(output_dir / "accuracy_vs_snr.png"))

    # ROC curves
    roc_data = compute_roc_curves(true_labels, probabilities)
    plot_roc_curves(roc_data, save_path=str(output_dir / "roc_curves.png"))

    # Export results
    export_results(
        {"snr_results": snr_results, "classification_report": report},
        filepath=str(output_dir / "results.json"),
    )

    print(f"\nAll results saved to {output_dir}/")


if __name__ == "__main__":
    main()
