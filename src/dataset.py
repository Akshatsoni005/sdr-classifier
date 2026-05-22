"""Synthetic IQ signal dataset generation for modulation classification.

Generates realistic RF signals with configurable impairments
for training and evaluating modulation classifiers.
"""

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
from typing import Optional, List, Tuple
from .dsp import ModulationType, MODULATION_NAMES, generate_modulated_signal


class ModulationDataset(Dataset):
    """PyTorch dataset of IQ signals with modulation labels.

    Each sample is a 2-channel signal (I and Q) of fixed length,
    labeled with its modulation type.

    Args:
        signals: Array of shape (N, 2, signal_length) — I/Q channels.
        labels: Array of shape (N,) — integer class labels.
        snrs: Array of shape (N,) — SNR per sample.
        transform: Optional transform to apply.
    """

    def __init__(
        self,
        signals: np.ndarray,
        labels: np.ndarray,
        snrs: np.ndarray,
        transform=None,
    ):
        self.signals = torch.from_numpy(signals).float()
        self.labels = torch.from_numpy(labels).long()
        self.snrs = torch.from_numpy(snrs).float()
        self.transform = transform

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        signal = self.signals[idx]
        if self.transform:
            signal = self.transform(signal)
        return signal, self.labels[idx], self.snrs[idx]


def generate_dataset(
    num_samples_per_class: int = 5000,
    signal_length: int = 1024,
    snr_range: Tuple[float, float] = (0.0, 20.0),
    sps: int = 8,
    mod_types: Optional[List[ModulationType]] = None,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate a synthetic modulation classification dataset.

    Creates signals for each modulation type at random SNR levels
    with realistic channel impairments including frequency offset
    and phase noise.

    Args:
        num_samples_per_class: Number of signals per modulation type.
        signal_length: Number of IQ samples per signal.
        snr_range: (min_snr, max_snr) in dB.
        sps: Samples per symbol.
        mod_types: List of modulation types (default: all 11).
        seed: Random seed for reproducibility.

    Returns:
        Tuple of (signals, labels, snrs).
            signals: (N, 2, signal_length) float32
            labels: (N,) int64
            snrs: (N,) float32
    """
    np.random.seed(seed)

    if mod_types is None:
        mod_types = list(ModulationType)

    num_classes = len(mod_types)
    total_samples = num_samples_per_class * num_classes

    signals = np.zeros((total_samples, 2, signal_length), dtype=np.float32)
    labels = np.zeros(total_samples, dtype=np.int64)
    snrs = np.zeros(total_samples, dtype=np.float32)

    idx = 0
    for class_id, mod_type in enumerate(mod_types):
        for _ in range(num_samples_per_class):
            # Random SNR for this sample
            snr = np.random.uniform(snr_range[0], snr_range[1])

            # Random impairments
            freq_offset = np.random.uniform(-0.01, 0.01)
            phase_noise = np.random.uniform(0.0, 0.05)

            # Generate signal
            i, q = generate_modulated_signal(
                mod_type=mod_type,
                num_samples=signal_length,
                sps=sps,
                snr_db=snr,
                freq_offset=freq_offset,
                phase_noise_std=phase_noise,
            )

            # Normalize to zero mean, unit variance
            iq = np.stack([i, q], axis=0)
            mean = iq.mean(axis=1, keepdims=True)
            std = iq.std(axis=1, keepdims=True) + 1e-8
            iq = (iq - mean) / std

            signals[idx] = iq
            labels[idx] = class_id
            snrs[idx] = snr
            idx += 1

    # Shuffle
    perm = np.random.permutation(total_samples)
    return signals[perm], labels[perm], snrs[perm]


def save_dataset(
    signals: np.ndarray,
    labels: np.ndarray,
    snrs: np.ndarray,
    filepath: str = "data/modulation_dataset.npz",
):
    """Save dataset to .npz file.

    Args:
        signals: Signal array.
        labels: Label array.
        snrs: SNR array.
        filepath: Output file path.
    """
    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, signals=signals, labels=labels, snrs=snrs)
    print(f"Dataset saved to {path} ({signals.shape[0]} samples)")


def load_dataset(
    filepath: str = "data/modulation_dataset.npz",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load dataset from .npz file.

    Args:
        filepath: Path to .npz file.

    Returns:
        Tuple of (signals, labels, snrs).
    """
    data = np.load(filepath)
    return data["signals"], data["labels"], data["snrs"]


def create_dataloaders(
    signals: np.ndarray,
    labels: np.ndarray,
    snrs: np.ndarray,
    batch_size: int = 64,
    train_ratio: float = 0.8,
    num_workers: int = 0,
) -> Tuple[DataLoader, DataLoader]:
    """Split dataset and create train/val DataLoaders.

    Args:
        signals: Signal array.
        labels: Label array.
        snrs: SNR array.
        batch_size: Batch size.
        train_ratio: Fraction of data for training.
        num_workers: DataLoader workers.

    Returns:
        Tuple of (train_loader, val_loader).
    """
    n = len(labels)
    split = int(n * train_ratio)

    train_ds = ModulationDataset(signals[:split], labels[:split], snrs[:split])
    val_ds = ModulationDataset(signals[split:], labels[split:], snrs[split:])

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    return train_loader, val_loader


def create_snr_dataloaders(
    signals: np.ndarray,
    labels: np.ndarray,
    snrs: np.ndarray,
    snr_levels: List[float] = [0, 5, 10, 15, 20],
    tolerance: float = 2.5,
    batch_size: int = 64,
) -> dict:
    """Create separate DataLoaders for each SNR level.

    Useful for evaluating accuracy at each SNR independently.

    Args:
        signals: Signal array.
        labels: Label array.
        snrs: SNR array.
        snr_levels: SNR levels to evaluate at.
        tolerance: SNR bin width (±tolerance around each level).
        batch_size: Batch size.

    Returns:
        Dict mapping SNR level to DataLoader.
    """
    loaders = {}
    for snr in snr_levels:
        mask = (snrs >= snr - tolerance) & (snrs <= snr + tolerance)
        if mask.sum() == 0:
            continue
        ds = ModulationDataset(signals[mask], labels[mask], snrs[mask])
        loaders[snr] = DataLoader(ds, batch_size=batch_size, shuffle=False)
    return loaders
