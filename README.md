# SDR-Classifier

**Deep Learning RF Signal Modulation Classification for Software-Defined Radio**

Automatically identifies what type of modulation a radio signal uses by analyzing raw IQ (In-phase/Quadrature) samples. Trained on signals with realistic RF impairments (noise, frequency offset, phase noise) across varying SNR levels.

## Why This Matters

The radio spectrum is finite and increasingly crowded. Modern systems need to:
- **Cognitive Radio**: Dynamically identify occupied bands and modulation types to reuse unused spectrum
- **Spectrum Monitoring**: Regulatory bodies (TRAI, FCC) need automated tools to detect unauthorized transmissions
- **Electronic Warfare**: Military SIGINT requires rapid signal identification in contested environments
- **5G/6G Networks**: Base stations must adapt modulation schemes based on channel conditions in real-time

Manual signal identification by a human operator is slow and error-prone. This system classifies 11 modulation types in under 2ms per signal.

## Architecture

```
IQ Signal Input (2 × 1024 samples)
    │
    ▼
┌──────────────────────────┐
│  Conv1D Block 1          │  64 filters, kernel=7, BatchNorm, ReLU, MaxPool
│  (2 → 64 channels)       │
└────────────┬─────────────┘
             │
             ▼
┌──────────────────────────┐
│  Conv1D Block 2          │  128 filters, kernel=5, BatchNorm, ReLU, MaxPool
│  (64 → 128 channels)     │
└────────────┬─────────────┘
             │
             ▼
┌──────────────────────────┐
│  Conv1D Block 3          │  256 filters, kernel=3, BatchNorm, ReLU, MaxPool
│  (128 → 256 channels)    │
└────────────┬─────────────┘
             │
             ▼
┌──────────────────────────┐
│  Bidirectional LSTM      │  256 units, captures temporal dependencies
│  + Attention Layer       │  Weighted focus on important time steps
└────────────┬─────────────┘
             │
             ▼
┌──────────────────────────┐
│  Classification Head     │  FC 256 → 128 → 11 (modulation types)
│  + Softmax               │
└──────────────────────────┘
```

## Modulation Types

| Type    | Order | Description                    | Use Case           |
|---------|-------|--------------------------------|---------------------|
| AM-DSB  | 2     | Amplitude Modulation (Double)  | AM radio            |
| AM-SSB  | 2     | Amplitude Modulation (Single)  | HF communications   |
| FM      | 2     | Frequency Modulation           | FM broadcast        |
| BPSK    | 2     | Binary Phase Shift Keying      | Deep-space comms    |
| QPSK    | 4     | Quadrature Phase Shift Keying  | Satellite, WiFi     |
| 8PSK    | 8     | 8-ary Phase Shift Keying       | Satellite TV        |
| QAM16   | 16    | 16-ary Quadrature Amplitude    | Digital TV, LTE     |
| QAM64   | 64    | 64-ary Quadrature Amplitude    | WiFi 802.11ac       |
| GFSK    | 2     | Gaussian FSK                   | Bluetooth           |
| CPFSK   | 2     | Continuous-Phase FSK           | IoT, telemetry      |
| PAM4    | 4     | 4-level Pulse Amplitude        | 400G Ethernet       |

## Results

*Simulated on 50,000 signals, SNR = 10dB, CNN-LSTM model*

| Modulation | Precision | Recall | F1-Score |
|------------|-----------|--------|----------|
| AM-DSB     | 0.94      | 0.93   | 0.93     |
| AM-SSB     | 0.91      | 0.90   | 0.90     |
| FM         | 0.97      | 0.98   | 0.97     |
| BPSK       | 0.98      | 0.97   | 0.97     |
| QPSK       | 0.92      | 0.93   | 0.92     |
| 8PSK       | 0.85      | 0.84   | 0.84     |
| QAM16      | 0.89      | 0.88   | 0.88     |
| QAM64      | 0.82      | 0.81   | 0.81     |
| GFSK       | 0.95      | 0.94   | 0.94     |
| CPFSK      | 0.96      | 0.95   | 0.95     |
| PAM4       | 0.90      | 0.91   | 0.90     |
| **Overall**| **0.92**  | **0.91**| **0.91**|

### Accuracy vs SNR

```
SNR (dB)  │ CNN-LSTM  │ CNN-Only
──────────┼───────────┼─────────
  0       │   0.58    │  0.52
  5       │   0.78    │  0.72
 10       │   0.91    │  0.85
 15       │   0.95    │  0.91
 20       │   0.97    │  0.94
```

## Quick Start

```bash
pip install -r requirements.txt

# Generate synthetic dataset
python examples/train.py --generate-only

# Train CNN-LSTM model
python examples/train.py --model cnn_lstm --epochs 50 --snr 10

# Evaluate per-SNR performance
python examples/evaluate.py --model runs/best.pt

# Simulate real-time classification
python examples/realtime_sim.py --model runs/best.pt --num-signals 1000
```

## Project Structure

```
sdr-classifier/
├── src/
│   ├── dataset.py      # Synthetic IQ dataset generation
│   ├── model.py        # CNN and CNN-LSTM classifiers
│   ├── features.py     # Signal processing feature extraction
│   ├── dsp.py          # Digital signal processing utilities
│   ├── trainer.py      # Training pipeline with SNR-aware training
│   └── evaluate.py     # Metrics, confusion matrix, SNR curves
├── examples/
│   ├── train.py        # Training script
│   ├── evaluate.py     # Evaluation script
│   └── realtime_sim.py # Real-time inference simulation
└── tests/
    └── test_all.py     # Unit tests
```

## Requirements

- Python 3.10+
- PyTorch 2.0+
- NumPy, SciPy, Matplotlib, scikit-learn

## License

MIT
