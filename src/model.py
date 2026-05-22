"""Deep learning models for RF signal modulation classification.

Two architectures:
1. CNNClassifier — lightweight CNN for edge deployment
2. CNNLSTMClassifier — CNN + BiLSTM + Attention for maximum accuracy
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple


class ConvBlock(nn.Sequential):
    """Conv1D + BatchNorm + ReLU + MaxPool + Dropout block."""

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3,
                 pool_size: int = 2, dropout: float = 0.3):
        pad = kernel_size // 2
        super().__init__(
            nn.Conv1d(in_ch, out_ch, kernel_size, padding=pad),
            nn.BatchNorm1d(out_ch),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(pool_size),
            nn.Dropout(dropout),
        )


class Attention(nn.Module):
    """Scaled dot-product attention over temporal dimension.

    Learns to weight different time steps based on their
    relevance for classification.
    """

    def __init__(self, hidden_size: int):
        super().__init__()
        self.attention = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.Tanh(),
            nn.Linear(hidden_size // 2, 1),
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Apply attention.

        Args:
            x: (batch, seq_len, hidden_size).

        Returns:
            Tuple of (context_vector, attention_weights).
        """
        weights = self.attention(x).squeeze(-1)  # (batch, seq_len)
        weights = F.softmax(weights, dim=1)
        context = torch.bmm(weights.unsqueeze(1), x).squeeze(1)  # (batch, hidden)
        return context, weights


class CNNClassifier(nn.Module):
    """Lightweight CNN modulation classifier.

    Three Conv1D blocks followed by global average pooling and
    a classification head. Designed for fast inference on edge
    devices — no recurrent layers.

    Args:
        num_classes: Number of modulation types.
        signal_length: Length of input IQ signal.
    """

    def __init__(self, num_classes: int = 11, signal_length: int = 1024):
        super().__init__()

        self.features = nn.Sequential(
            ConvBlock(2, 64, kernel_size=7, pool_size=4),     # 2 → 64
            ConvBlock(64, 128, kernel_size=5, pool_size=4),   # 64 → 128
            ConvBlock(128, 256, kernel_size=3, pool_size=2),  # 128 → 256
        )

        # Global average pooling
        self.gap = nn.AdaptiveAvgPool1d(1)

        self.classifier = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: (batch, 2, signal_length) — IQ signal.

        Returns:
            (batch, num_classes) — class logits.
        """
        x = self.features(x)          # (batch, 256, T')
        x = self.gap(x).squeeze(-1)   # (batch, 256)
        x = self.classifier(x)        # (batch, num_classes)
        return x


class CNNLSTMClassifier(nn.Module):
    """CNN + Bidirectional LSTM + Attention classifier.

    The CNN extracts local spectral features, the BiLSTM captures
    temporal dependencies across the signal, and attention focuses
    on the most discriminative time steps.

    This architecture achieves the highest accuracy for modulation
    classification, especially at low SNR.

    Args:
        num_classes: Number of modulation types.
        signal_length: Length of input IQ signal.
        lstm_hidden: LSTM hidden state size.
    """

    def __init__(self, num_classes: int = 11, signal_length: int = 1024,
                 lstm_hidden: int = 256):
        super().__init__()

        self.cnn = nn.Sequential(
            ConvBlock(2, 64, kernel_size=7, pool_size=4),
            ConvBlock(64, 128, kernel_size=5, pool_size=4),
            ConvBlock(128, 256, kernel_size=3, pool_size=2),
        )

        # Bidirectional LSTM
        self.lstm = nn.LSTM(
            input_size=256,
            hidden_size=lstm_hidden,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=0.3,
        )

        # Attention over LSTM outputs
        self.attention = Attention(lstm_hidden * 2)  # *2 for bidirectional

        self.classifier = nn.Sequential(
            nn.Linear(lstm_hidden * 2, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: (batch, 2, signal_length) — IQ signal.

        Returns:
            (batch, num_classes) — class logits.
        """
        # CNN feature extraction
        x = self.cnn(x)                    # (batch, 256, T')

        # Reshape for LSTM: (batch, channels, time) → (batch, time, channels)
        x = x.permute(0, 2, 1)             # (batch, T', 256)

        # Bidirectional LSTM
        lstm_out, _ = self.lstm(x)         # (batch, T', 512)

        # Attention
        context, _ = self.attention(lstm_out)  # (batch, 512)

        # Classification
        logits = self.classifier(context)  # (batch, num_classes)
        return logits

    def forward_with_attention(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass returning attention weights for visualization.

        Args:
            x: (batch, 2, signal_length).

        Returns:
            Tuple of (logits, attention_weights).
        """
        features = self.cnn(x).permute(0, 2, 1)
        lstm_out, _ = self.lstm(features)
        context, attn_weights = self.attention(lstm_out)
        logits = self.classifier(context)
        return logits, attn_weights


def build_model(
    architecture: str = "cnn_lstm",
    num_classes: int = 11,
    signal_length: int = 1024,
) -> nn.Module:
    """Factory function to build a model by name.

    Args:
        architecture: 'cnn' or 'cnn_lstm'.
        num_classes: Number of classes.
        signal_length: Input signal length.

    Returns:
        Initialized model.
    """
    if architecture == "cnn":
        return CNNClassifier(num_classes, signal_length)
    elif architecture == "cnn_lstm":
        return CNNLSTMClassifier(num_classes, signal_length)
    else:
        raise ValueError(f"Unknown architecture: {architecture}. Use 'cnn' or 'cnn_lstm'.")
