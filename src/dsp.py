"""Digital signal processing utilities for RF signal generation and manipulation.

Provides functions to generate realistic modulated signals with
channel impairments, compute spectral features, and perform
matched filtering — the bread and butter of DSP engineering.
"""

import numpy as np
from typing import Tuple, Optional
from enum import Enum


class ModulationType(Enum):
    """Supported modulation types with their constellation order."""
    AM_DSB = ("AM-DSB", 2)
    AM_SSB = ("AM-SSB", 2)
    FM = ("FM", 2)
    BPSK = ("BPSK", 2)
    QPSK = ("QPSK", 4)
    PSK8 = ("8PSK", 8)
    QAM16 = ("QAM16", 16)
    QAM64 = ("QAM64", 64)
    GFSK = ("GFSK", 2)
    CPFSK = ("CPFSK", 2)
    PAM4 = ("PAM4", 4)


MODULATION_NAMES = [m.value[0] for m in ModulationType]


def generate_bits(num_bits: int) -> np.ndarray:
    """Generate random bits.

    Args:
        num_bits: Number of bits to generate.

    Returns:
        Array of 0s and 1s.
    """
    return np.random.randint(0, 2, size=num_bits)


def generate_symbols(mod_type: ModulationType, num_symbols: int) -> np.ndarray:
    """Generate modulated symbols for a given modulation type.

    Args:
        mod_type: Modulation type enum.
        num_symbols: Number of symbols to generate.

    Returns:
        Complex symbol array.
    """
    name, order = mod_type.value

    if name in ("AM-DSB", "AM-SSB", "FM", "GFSK", "CPFSK"):
        # Continuous modulations: random amplitudes/phases
        return np.exp(1j * 2 * np.pi * np.random.uniform(0, 1, num_symbols))

    bits_per_symbol = int(np.log2(order))
    num_bits = num_symbols * bits_per_symbol
    bits = generate_bits(num_bits)

    if name == "BPSK":
        # 0 → +1, 1 → -1
        return 1 - 2 * bits

    elif name == "QPSK":
        # Gray-coded QPSK
        symbols = bits.reshape(-1, 2)
        i_vals = 1 - 2 * symbols[:, 0]
        q_vals = 1 - 2 * symbols[:, 1]
        return (i_vals + 1j * q_vals) / np.sqrt(2)

    elif name == "8PSK":
        symbols = bits.reshape(-1, 3)
        indices = symbols[:, 0] * 4 + symbols[:, 1] * 2 + symbols[:, 2]
        angles = 2 * np.pi * indices / 8
        return np.exp(1j * angles)

    elif name == "QAM16":
        symbols = bits.reshape(-1, 4)
        i_vals = (1 - 2 * symbols[:, 0]) * (1 + 2 * (1 - symbols[:, 1]))
        q_vals = (1 - 2 * symbols[:, 2]) * (1 + 2 * (1 - symbols[:, 3]))
        return (i_vals + 1j * q_vals) / np.sqrt(10)

    elif name == "QAM64":
        symbols = bits.reshape(-1, 6)
        i_bits = symbols[:, :3]
        q_bits = symbols[:, 3:]
        i_vals = (1 - 2 * i_bits[:, 0]) * (4 - (i_bits[:, 1] * 2 + i_bits[:, 2]))
        q_vals = (1 - 2 * q_bits[:, 0]) * (4 - (q_bits[:, 1] * 2 + q_bits[:, 2]))
        return (i_vals + 1j * q_vals) / np.sqrt(42)

    elif name == "PAM4":
        symbols = bits.reshape(-1, 2)
        levels = symbols[:, 0] * 2 + symbols[:, 1]
        pam_map = np.array([-3, -1, 1, 3])
        return pam_map[levels] / np.sqrt(5)

    raise ValueError(f"Unknown modulation: {name}")


def add_channel_impairments(
    signal: np.ndarray,
    snr_db: float = 10.0,
    freq_offset: float = 0.0,
    phase_noise_std: float = 0.0,
    timing_offset: float = 0.0,
    fs: float = 1.0,
) -> np.ndarray:
    """Add realistic RF channel impairments to a signal.

    Models the distortions a signal encounters in a real radio
    channel: additive noise, frequency drift, phase jitter,
    and timing misalignment.

    Args:
        signal: Complex baseband signal.
        snr_db: Signal-to-noise ratio in dB.
        freq_offset: Normalized frequency offset (cycles/sample).
        phase_noise_std: Standard deviation of phase noise (radians).
        timing_offset: Fractional sample timing offset.
        fs: Sampling frequency.

    Returns:
        Impaired complex signal.
    """
    n = len(signal)
    t = np.arange(n) / fs

    # 1. Additive White Gaussian Noise (AWGN)
    signal_power = np.mean(np.abs(signal) ** 2)
    snr_linear = 10 ** (snr_db / 10)
    noise_power = signal_power / snr_linear
    noise = np.sqrt(noise_power / 2) * (
        np.random.randn(n) + 1j * np.random.randn(n)
    )
    signal = signal + noise

    # 2. Frequency offset (Doppler, LO mismatch)
    if freq_offset != 0:
        signal = signal * np.exp(1j * 2 * np.pi * freq_offset * t)

    # 3. Phase noise (LO phase jitter)
    if phase_noise_std > 0:
        phase = np.cumsum(np.random.randn(n) * phase_noise_std)
        signal = signal * np.exp(1j * phase)

    # 4. Timing offset (sample timing misalignment)
    if timing_offset != 0:
        n = len(signal)
        # Fractional delay via linear interpolation
        delay_samples = int(timing_offset * n)
        if delay_samples != 0:
            signal = np.roll(signal, delay_samples)

    return signal


def generate_modulated_signal(
    mod_type: ModulationType,
    num_samples: int = 1024,
    sps: int = 8,
    snr_db: float = 10.0,
    freq_offset: float = 0.0,
    phase_noise_std: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate a complete modulated signal with impairments.

    Args:
        mod_type: Modulation type.
        num_samples: Total number of IQ samples.
        sps: Samples per symbol.
        snr_db: Signal-to-noise ratio in dB.
        freq_offset: Normalized frequency offset.
        phase_noise_std: Phase noise standard deviation.

    Returns:
        Tuple of (I, Q) arrays each of length num_samples.
    """
    name = mod_type.value[0]
    num_symbols = num_samples // sps + 1

    # Generate symbols
    symbols = generate_symbols(mod_type, num_symbols)

    # Upsample and pulse shape (raised cosine)
    upsampled = np.zeros(num_symbols * sps, dtype=complex)
    upsampled[::sps] = symbols

    # Root raised cosine filter (simplified)
    beta = 0.35
    span = 8
    t_rc = np.arange(-span * sps, span * sps + 1) / sps
    h = np.zeros_like(t_rc)
    for i, t in enumerate(t_rc):
        if t == 0:
            h[i] = 1 - beta + 4 * beta / np.pi
        elif abs(t) == 1 / (4 * beta):
            h[i] = (beta / np.sqrt(2)) * (
                (1 + 2 / np.pi) * np.sin(np.pi / (4 * beta))
                + (1 - 2 / np.pi) * np.cos(np.pi / (4 * beta))
            )
        else:
            num = np.sin(np.pi * t * (1 - beta)) + 4 * beta * t * np.cos(np.pi * t * (1 + beta))
            den = np.pi * t * (1 - (4 * beta * t) ** 2)
            h[i] = num / den if den != 0 else 0

    h = h / np.sqrt(np.sum(h ** 2))  # Normalize energy
    filtered = np.convolve(upsampled, h, mode="same")

    # AM modulation applies amplitude modulation
    if name == "AM-DSB":
        carrier = np.exp(1j * 2 * np.pi * 0.1 * np.arange(len(filtered)))
        filtered = np.abs(filtered) * carrier
    elif name == "AM-SSB":
        analytic = filtered + 1j * np.imag(np.fft.ifft(
            np.fft.fft(filtered) * (1 + np.sign(np.fft.fftfreq(len(filtered))))
        ))
        filtered = analytic

    # Trim to desired length
    signal = filtered[:num_samples]
    if len(signal) < num_samples:
        signal = np.pad(signal, (0, num_samples - len(signal)))

    # Add impairments
    signal = add_channel_impairments(
        signal, snr_db=snr_db, freq_offset=freq_offset,
        phase_noise_std=phase_noise_std,
    )

    # Return I and Q separately
    return np.real(signal).astype(np.float32), np.imag(signal).astype(np.float32)


def compute_power_spectral_density(
    signal: np.ndarray, fs: float = 1.0, nperseg: int = 256
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute power spectral density via Welch's method.

    Args:
        signal: Real-valued time-domain signal.
        fs: Sampling frequency.
        nperseg: Length of each segment.

    Returns:
        Tuple of (frequencies, psd).
    """
    from scipy.signal import welch
    f, pxx = welch(signal, fs=fs, nperseg=nperseg)
    return f, pxx


def iq_to_complex(i: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Combine I and Q arrays into complex signal.

    Args:
        i: In-phase component.
        q: Quadrature component.

    Returns:
        Complex signal.
    """
    return i.astype(np.float64) + 1j * q.astype(np.float64)


def matched_filter(signal: np.ndarray, sps: int = 8) -> np.ndarray:
    """Apply a matched (root raised cosine) filter.

    Args:
        signal: Input signal.
        sps: Samples per symbol.

    Returns:
        Filtered signal.
    """
    beta = 0.35
    span = 6
    t = np.arange(-span * sps, span * sps + 1) / sps
    h = np.sinc(t) * np.cos(np.pi * beta * t) / (1 - (2 * beta * t) ** 2)
    # Handle singularities
    h[np.isnan(h)] = np.sinc(0)
    h = h / np.sqrt(np.sum(h ** 2))
    return np.convolve(signal, h, mode="same")


def estimate_snr(signal: np.ndarray) -> float:
    """Estimate SNR of a signal using spectral method.

    Divides the signal into signal band (center 80%) and
    noise band (edges 20%) to estimate SNR.

    Args:
        signal: Real-valued signal.

    Returns:
        Estimated SNR in dB.
    """
    n = len(signal)
    fft_mag = np.abs(np.fft.fft(signal)) ** 2
    center = n // 2
    bandwidth = int(n * 0.4)

    signal_power = np.mean(fft_mag[center - bandwidth:center + bandwidth])
    noise_indices = np.concatenate([
        np.arange(0, center - bandwidth),
        np.arange(center + bandwidth, n),
    ])
    noise_power = np.mean(fft_mag[noise_indices]) if len(noise_indices) > 0 else 1e-10

    if noise_power <= 0:
        return 60.0
    return 10 * np.log10(signal_power / noise_power)
