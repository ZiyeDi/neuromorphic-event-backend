"""Out1/Out2 waveform and phase-space figures."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from neuromorphic_event_backend.visualization.event_plots import _save


def plot_waveforms(
    waveforms: pd.DataFrame, output_base: Path, formats: list[str], dpi: int
) -> None:
    """Plot example surrogate input and outputs with an explicit title."""
    fig, axes = plt.subplots(3, 1, figsize=(8, 6), sharex=True)
    time_ms = waveforms["timestamp_us"] / 1000
    axes[0].plot(time_ms, waveforms["vin_v"], color="#4a5568")
    axes[1].plot(time_ms, waveforms["out1_v"], color="#c53030")
    axes[2].plot(time_ms, waveforms["out2_v"], color="#2b6cb0")
    axes[0].set_ylabel("Input (a.u.)")
    axes[1].set_ylabel("Out1 (a.u.)")
    axes[2].set_ylabel("Out2 (a.u.)")
    axes[2].set_xlabel("Time (ms)")
    fig.suptitle("Synthetic surrogate waveforms — not measured NbO₂ data")
    _save(fig, output_base, formats, dpi)


def plot_phase_portrait(
    waveforms: pd.DataFrame, output_base: Path, formats: list[str], dpi: int
) -> None:
    """Plot the two-channel surrogate phase portrait."""
    fig, axis = plt.subplots(figsize=(5, 4.5))
    axis.plot(waveforms["out1_v"], waveforms["out2_v"], linewidth=0.8, alpha=0.85)
    axis.set_xlabel("Out1 (a.u.)")
    axis.set_ylabel("Out2 (a.u.)")
    axis.set_title("Synthetic surrogate phase portrait")
    _save(fig, output_base, formats, dpi)
