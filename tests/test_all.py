"""Unit tests for SDR-Classifier."""

import numpy as np
import torch
import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.dsp import (
    ModulationType, generate_modulated_signal, generate_symbols,
    add_channel_impairments, iq_to_complex, estimate_snr,
    compute_power_spectral_density, matched_filter,
    MODULATION_NAMES,
)
from src.dataset import generate_dataset, ModulationDataset
from src.model import CNNClassifier, CNNLSTMClassifier, build_model
from src.features import (
    compute_fft, compute_spectrogram, compute_autocorrelation,
    compute_instantaneous_features, extract_all_features,
)


# ─── DSP Tests ───────────────────────────────────────────

class TestDSP:
    def test_modulation_types(self):
        assert len(ModulationType) == 11
        assert len(MODULATION_NAMES) == 11

    def test_generate_symbols(self):
        for mod_type in ModulationType:
            symbols = generate_symbols(mod_type, 100)
            assert len(symbols) == 100
            assert np.iscomplexobj(symbols) or np.isrealobj(symbols)

    def test_generate_modulated_signal(self):
        for mod_type in ModulationType:
            i, q = generate_modulated_signal(mod_type, num_samples=1024, snr_db=10)
            assert len(i) == 1024
            assert len(q) == 1024
            assert i.dtype == np.float32
            assert q.dtype == np.float32

    def test_channel_impairments(self):
        signal = np.exp(1j * np.random.randn(1024))
        impaired = add_channel_impairments(signal, snr_db=10, freq_offset=0.01)
        assert len(impaired) == len(signal)
        assert np.iscomplexobj(impaired)

    def test_iq_to_complex(self):
        i = np.random.randn(100)
        q = np.random.randn(100)
        c = iq_to_complex(i, q)
        assert np.iscomplexobj(c)
        assert np.allclose(np.real(c), i)
        assert np.allclose(np.imag(c), q)

    def test_snr_estimation(self):
        # Clean signal should have high estimated SNR
        t = np.linspace(0, 1, 1024)
        clean = np.sin(2 * np.pi * 10 * t)
        snr = estimate_snr(clean)
        assert snr > 0  # Should detect signal

    def test_psd(self):
        signal = np.random.randn(1024)
        f, pxx = compute_power_spectral_density(signal)
        assert len(f) == len(pxx)
        assert np.all(pxx >= 0)

    def test_matched_filter(self):
        signal = np.random.randn(1024)
        filtered = matched_filter(signal, sps=8)
        assert len(filtered) == len(signal)


# ─── Dataset Tests ───────────────────────────────────────

class TestDataset:
    def test_generate_small_dataset(self):
        signals, labels, snrs = generate_dataset(
            num_samples_per_class=10,
            signal_length=256,
            snr_range=(5.0, 15.0),
            seed=123,
        )
        total = 10 * 11  # 10 samples * 11 classes
        assert signals.shape == (total, 2, 256)
        assert labels.shape == (total,)
        assert snrs.shape == (total,)
        assert set(labels.tolist()) == set(range(11))

    def test_dataset_normalization(self):
        signals, _, _ = generate_dataset(
            num_samples_per_class=5, signal_length=256, seed=0
        )
        # Each sample should be roughly zero-mean
        means = signals.mean(axis=2)
        assert np.abs(means).max() < 0.1

    def test_dataset_class(self):
        signals, labels, snrs = generate_dataset(
            num_samples_per_class=5, signal_length=256, seed=0
        )
        ds = ModulationDataset(signals, labels, snrs)
        assert len(ds) == 55
        signal, label, snr = ds[0]
        assert signal.shape == (2, 256)
        assert isinstance(label.item(), int)


# ─── Model Tests ─────────────────────────────────────────

class TestModels:
    def test_cnn_forward(self):
        model = CNNClassifier(num_classes=11, signal_length=1024)
        x = torch.randn(4, 2, 1024)
        out = model(x)
        assert out.shape == (4, 11)

    def test_cnn_lstm_forward(self):
        model = CNNLSTMClassifier(num_classes=11, signal_length=1024)
        x = torch.randn(4, 2, 1024)
        out = model(x)
        assert out.shape == (4, 11)

    def test_cnn_lstm_attention(self):
        model = CNNLSTMClassifier(num_classes=11, signal_length=1024)
        x = torch.randn(2, 2, 1024)
        logits, attn = model.forward_with_attention(x)
        assert logits.shape == (2, 11)
        assert attn.shape[0] == 2  # batch

    def test_build_model(self):
        for arch in ["cnn", "cnn_lstm"]:
            model = build_model(arch, num_classes=11)
            x = torch.randn(1, 2, 1024)
            out = model(x)
            assert out.shape == (1, 11)

    def test_model_gradients(self):
        model = CNNClassifier(num_classes=11, signal_length=1024)
        x = torch.randn(2, 2, 1024)
        out = model(x)
        loss = out.sum()
        loss.backward()
        # All parameters should have gradients
        for p in model.parameters():
            assert p.grad is not None

    def test_model_different_signal_lengths(self):
        for length in [256, 512, 1024]:
            model = build_model("cnn", num_classes=11, signal_length=length)
            x = torch.randn(1, 2, length)
            out = model(x)
            assert out.shape == (1, 11)


# ─── Feature Tests ───────────────────────────────────────

class TestFeatures:
    def test_fft(self):
        signal = np.sin(2 * np.pi * 10 * np.linspace(0, 1, 1024))
        freqs, mag = compute_fft(signal)
        assert len(freqs) == 512
        assert len(mag) == 512
        assert np.all(mag >= 0)

    def test_spectrogram(self):
        signal = np.random.randn(1024)
        f, t, Sxx = compute_spectrogram(signal)
        assert Sxx.shape[0] == len(f)
        assert Sxx.shape[1] == len(t)

    def test_autocorrelation(self):
        # Sine wave should have periodic autocorrelation
        t = np.linspace(0, 1, 1024)
        signal = np.sin(2 * np.pi * 10 * t)
        acf = compute_autocorrelation(signal, max_lag=100)
        assert len(acf) == 101
        assert acf[0] > 0.9  # Should be close to 1 at lag 0

    def test_instantaneous_features(self):
        signal = np.sin(2 * np.pi * 10 * np.linspace(0, 1, 1024))
        amp, phase, freq = compute_instantaneous_features(signal)
        assert len(amp) == 1024
        assert len(phase) == 1024
        assert len(freq) == 1024
        assert np.all(amp >= 0)

    def test_extract_all_features(self):
        signal = np.random.randn(1024)
        features = extract_all_features(signal)
        assert len(features) > 0
        assert features.dtype == np.float32


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
