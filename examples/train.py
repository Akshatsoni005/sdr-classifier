"""Train modulation classification model.

Usage:
    python examples/train.py --model cnn_lstm --epochs 50 --snr 10
    python examples/train.py --generate-only  # Just create the dataset
"""

import argparse
import sys
import torch
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.dataset import generate_dataset, save_dataset, load_dataset, create_dataloaders
from src.model import build_model
from src.trainer import train


def main():
    parser = argparse.ArgumentParser(description="Train modulation classifier")
    parser.add_argument("--model", choices=["cnn", "cnn_lstm"], default="cnn_lstm")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--snr", type=float, default=10.0, help="Max SNR for training data")
    parser.add_argument("--samples", type=int, default=5000, help="Samples per class")
    parser.add_argument("--signal-length", type=int, default=1024)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--output", type=str, default="runs/best.pt")
    parser.add_argument("--data", type=str, default="data/modulation_dataset.npz")
    parser.add_argument("--generate-only", action="store_true", help="Only generate dataset")
    args = parser.parse_args()

    # Generate or load dataset
    data_path = Path(args.data)
    if not data_path.exists():
        print(f"Generating dataset ({args.samples} samples/class, SNR 0-{args.snr}dB)...")
        signals, labels, snrs = generate_dataset(
            num_samples_per_class=args.samples,
            signal_length=args.signal_length,
            snr_range=(0.0, args.snr),
        )
        save_dataset(signals, labels, snrs, str(data_path))
    else:
        print(f"Loading dataset from {data_path}")
        signals, labels, snrs = load_dataset(str(data_path))

    if args.generate_only:
        print("Dataset generated. Exiting.")
        return

    print(f"Dataset: {signals.shape[0]} samples, {len(set(labels))} classes")
    print(f"SNR range: {snrs.min():.1f} - {snrs.max():.1f} dB")

    # Create data loaders
    train_loader, val_loader = create_dataloaders(
        signals, labels, snrs, batch_size=args.batch_size
    )

    # Build model
    model = build_model(args.model, num_classes=11, signal_length=args.signal_length)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"\nModel: {args.model} ({total_params:,} parameters)")

    # Train
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on: {device}\n")

    history = train(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        num_epochs=args.epochs,
        lr=args.lr,
        patience=args.patience,
        device=device,
        save_path=args.output,
    )

    print(f"\nDone. Best model saved to {args.output}")
    print(f"Final val accuracy: {history.val_accuracy[-1]:.4f}")


if __name__ == "__main__":
    main()
