"""Signal processing feature extraction for RF analysis.

Provides classical DSP features that complement the neural network
approach — useful for analysis, visualization, and hybrid systems.
"""

import numpy as np
from typing import Tuple, Optional
from scipy.signal import hilbert, stft
from scipy.fft import fft, fftfreq


def compute_fft(signal: np.ndarray, fs: float = 1.0) -> Tuple[np.ndarray, np.ndarray]:
    """Compute magnitude spectrum of a signal.

    Args:
        signal: Real-valued time-domain signal.
        fs: Sampling frequency.

    Returns:
        Tuple of (frequencies, magnitude_spectrum).
    """
    n = len(signal)
    spectrum = fft(signal)
    freqs = fftfreq(n, d=1.0 / fs)
    magnitude = np.abs(spectrum) / n
    # Return only positive frequencies
    half = n // 2
    return freqs[:half], magnitude[:half]


def compute_spectrogram(
    signal: np.ndarray,
    n_fft: int = 256,
    hop_length: int = 128,
    fs: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute Short-Time Fourier Transform spectrogram.

    Args:
        signal: Real-valued signal.
        n_fft: FFT size.
        hop_length: Hop between windows.
        fs: Sampling frequency.

    Returns:
        Tuple of (frequencies, times, magnitude_spectrogram).
    """
    f, t, Zxx = stft(signal, fs=fs, nperseg=n_fft, noverlap=n_fft - hop_length)
    return f, t, np.abs(Zxx)


def compute_autocorrelation(signal: np.ndarray, max_lag: int = 100) -> np.ndarray:
    """Compute normalized autocorrelation function.

    Useful for detecting periodicity — key for distinguishing
    between different modulation types.

    Args:
        signal: Real-valued signal.
        max_lag: Maximum lag to compute.

    Returns:
        Autocorrelation values for lags 0 to max_lag.
    """
    n = len(signal)
    signal = signal - np.mean(signal)
    var = np.var(signal)
    if var < 1e-10:
        return np.zeros(max_lag + 1)

    autocorr = np.correlate(signal, signal, mode="full")
    autocorr = autocorr[n - 1: n + max_lag]  # Positive lags only
    autocorr = autocorr / (var * n)  # Normalize
    return autocorr


def compute_instantaneous_features(
    signal: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract instantaneous amplitude, phase, and frequency.

    Uses the analytic signal (via Hilbert transform) to extract
    envelope and phase features critical for modulation identification.

    Args:
        signal: Real-valued signal.

    Returns:
        Tuple of (instantaneous_amplitude, instantaneous_phase, instantaneous_frequency).
    """
    analytic = hilbert(signal)

    # Instantaneous amplitude (envelope)
    inst_amp = np.abs(analytic)

    # Instantaneous phase
    inst_phase = np.unwrap(np.angle(analytic))

    # Instantaneous frequency (derivative of phase)
    inst_freq = np.diff(inst_phase) / (2 * np.pi)
    # Pad to match length
    inst_freq = np.append(inst_freq, inst_freq[-1])

    return inst_amp, inst_phase, inst_freq


def compute_cyclostationary_features(
    signal: np.ndarray, alpha: float = 0.25
) -> np.ndarray:
    """Compute spectral correlation at a given cycle frequency.

    Cyclostationary analysis reveals periodicity in signal
    statistics — different modulations have distinct cyclic
    spectra that serve as fingerprints.

    Args:
        signal: Complex or real signal.
        alpha: Cycle frequency (normalized).

    Returns:
        Spectral correlation function magnitude.
    """
    n = len(signal)
    t = np.arange(n)

    # Modulate by exp(+j*pi*alpha*t) and exp(-j*pi*alpha*t)
    pos_shift = signal * np.exp(1j * np.pi * alpha * t)
    neg_shift = np.conj(signal) * np.exp(-1j * np.pi * alpha * t)

    # Cross-spectral density via FFT product
    S_pos = fft(pos_shift)
    S_neg = fft(neg_shift)
    scf = S_pos * np.conj(S_neg) / n

    return np.abs(scf)


def compute_higher_order_statistics(signal: np.ndarray) -> dict:
    """Compute higher-order statistics for signal characterization.

    Modulation types have distinct higher-order moment patterns
    that serve as classification features.

    Args:
        signal: Real-valued signal.

    Returns:
        Dict with kurtosis, skewness, and higher moments.
    """
    centered = signal - np.mean(signal)
    std = np.std(centered)
    if std < 1e-10:
        return {"kurtosis": 0, "skewness": 0, "variance": 0, "peak_to_rms": 0}

    normalized = centered / std

    return {
        "kurtosis": float(np.mean(normalized ** 4) - 3),  # Excess kurtosis
        "skewness": float(np.mean(normalized ** 3)),
        "variance": float(np.var(signal)),
        "peak_to_rms": float(np.max(np.abs(signal)) / np.sqrt(np.mean(signal ** 2))),
    }


def extract_all_features(signal: np.ndarray) -> np.ndarray:
    """Extract a complete feature vector from an IQ signal.

    Combines instantaneous features, spectral features, and
    higher-order statistics into a single feature vector.

    Args:
        signal: Real-valued signal (I or Q component).

    Returns:
        Feature vector.
    """
    features = []

    # Instantaneous features
    inst_amp, inst_phase, inst_freq = compute_instantaneous_features(signal)
    features.extend([
        np.mean(inst_amp),
        np.std(inst_amp),
        np.mean(inst_freq),
        np.std(inst_freq),
        np.std(inst_phase),
    ])

    # Higher-order statistics
    hos = compute_higher_order_statistics(signal)
    features.extend(list(hos.values()))

    # Autocorrelation peak
    acf = compute_autocorrelation(signal, max_lag=50)
    features.append(np.max(np.abs(acf[1:])))  # Peak excluding lag 0

    # Spectral features
    freqs, mag = compute_fft(signal)
    features.extend([
        np.mean(mag),
        np.std(mag),
        freqs[np.argmax(mag)],  # Peak frequency
    ])

    return np.array(features, dtype=np.float32)
