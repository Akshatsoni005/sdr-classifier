"""Simulate real-time signal classification.

Generates random signal bursts and classifies each one,
measuring inference latency — simulating an SDR receiver
processing incoming signals in real-time.

Usage:
    python examples/realtime_sim.py --model runs/best.pt --num-signals 1000
"""

import argparse
import sys
import time
import numpy as np
import torch
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.dataset import MODULATION_NAMES
from src.model import build_model
from src.trainer import load_checkpoint
from src.dsp import ModulationType, generate_modulated_signal


def main():
    parser = argparse.ArgumentParser(description="Real-time classification simulation")
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--arch", choices=["cnn", "cnn_lstm"], default="cnn_lstm")
    parser.add_argument("--num-signals", type=int, default=1000)
    parser.add_argument("--signal-length", type=int, default=1024)
    parser.add_argument("--snr", type=float, default=10.0)
    args = parser.parse_args()

    # Load model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(args.arch, num_classes=11, signal_length=args.signal_length)
    model = load_checkpoint(model, args.model, device)
    model.eval()

    mod_types = list(ModulationType)
    latencies = []
    correct = 0

    print(f"\nSimulating {args.num_signals} signal bursts at SNR={args.snr}dB...")
    print(f"Device: {device}\n")
    print(f"{'#':>6} | {'True':<8} | {'Predicted':<8} | {'Conf':>6} | {'Latency':>10}")
    print("-" * 55)

    for i in range(args.num_signals):
        # Random modulation type
        true_class = np.random.randint(0, len(mod_types))
        mod_type = mod_types[true_class]

        # Generate signal
        snr = args.snr + np.random.uniform(-3, 3)  # Vary SNR slightly
        i_sig, q_sig = generate_modulated_signal(
            mod_type=mod_type,
            num_samples=args.signal_length,
            snr_db=snr,
        )

        # Prepare input
        iq = np.stack([i_sig, q_sig], axis=0)
        mean = iq.mean(axis=1, keepdims=True)
        std = iq.std(axis=1, keepdims=True) + 1e-8
        iq = (iq - mean) / std
        x = torch.from_numpy(iq).float().unsqueeze(0).to(device)

        # Classify
        t0 = time.perf_counter()
        with torch.no_grad():
            logits = model(x)
            probs = torch.softmax(logits, dim=1)
        t1 = time.perf_counter()

        latency_ms = (t1 - t0) * 1000
        latencies.append(latency_ms)

        pred_class = probs.argmax(dim=1).item()
        confidence = probs[0, pred_class].item()
        is_correct = pred_class == true_class
        correct += is_correct

        if i < 20 or (i + 1) % 100 == 0:  # Print first 20 and every 100th
            true_name = MODULATION_NAMES[true_class]
            pred_name = MODULATION_NAMES[pred_class]
            status = "" if is_correct else " X"
            print(f"{i+1:6d} | {true_name:<8} | {pred_name:<8} | {confidence:5.1%} | {latency_ms:8.2f}ms{status}")

    # Summary
    accuracy = correct / args.num_signals
    avg_latency = np.mean(latencies)
    p50_latency = np.percentile(latencies, 50)
    p99_latency = np.percentile(latencies, 99)

    print(f"\n{'='*55}")
    print(f"  Results: {args.num_signals} signals, SNR={args.snr}dB")
    print(f"{'='*55}")
    print(f"  Accuracy:       {accuracy:.4f} ({correct}/{args.num_signals})")
    print(f"  Avg latency:    {avg_latency:.2f} ms")
    print(f"  P50 latency:    {p50_latency:.2f} ms")
    print(f"  P99 latency:    {p99_latency:.2f} ms")
    print(f"  Throughput:     {1000/avg_latency:.0f} signals/sec")
    print(f"{'='*55}")


if __name__ == "__main__":
    main()
