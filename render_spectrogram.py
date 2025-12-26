#!/usr/bin/env python3
"""
Stereo Spectrogram Renderer

Renders a dual-channel spectrogram from a stereo WAV file, with each channel
displayed in a distinct color (red for left, teal for right) using additive
blending on a black background.
"""

import argparse
import wave
import warnings
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap


def make_colormap(color: str) -> LinearSegmentedColormap:
    """Create a black-to-color gradient colormap."""
    gradients = {
        "red":  [(0, "#000000"), (0.5, "#aa0000"), (1, "#ff4d4d")],
        "teal": [(0, "#000000"), (0.5, "#00a08a"), (1, "#2fffd2")],
    }
    return LinearSegmentedColormap.from_list(f"{color}_on_black", gradients[color])


def read_stereo_wav(path: str) -> tuple[np.ndarray, np.ndarray, int]:
    """
    Read a stereo WAV file and return normalized float arrays.
    
    Returns:
        Tuple of (left_channel, right_channel, sample_rate)
    """
    with wave.open(path, "rb") as wf:
        if wf.getnchannels() != 2:
            raise ValueError("WAV must be stereo (2 channels)")
        
        sample_rate = wf.getframerate()
        raw_bytes = wf.readframes(wf.getnframes())
        sample_width = wf.getsampwidth()

    if sample_width == 2:
        data = np.frombuffer(raw_bytes, dtype=np.int16).astype(np.float64) / 32768.0
    elif sample_width == 4:
        data = np.frombuffer(raw_bytes, dtype=np.float32).astype(np.float64)
    else:
        raise ValueError(f"Unsupported sample width: {sample_width} bytes")
    
    data = data.reshape(-1, 2)
    return data[:, 0], data[:, 1], sample_rate


def compute_spectrogram(signal: np.ndarray, sample_rate: int, 
                        nfft: int, noverlap: int) -> np.ndarray:
    """Compute power spectrogram in dB scale using matplotlib's specgram."""
    fig = plt.figure()
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "divide by zero", RuntimeWarning)
        spec, _, _, _ = plt.specgram(signal, NFFT=nfft, Fs=sample_rate, noverlap=noverlap)
    plt.close(fig)
    return 10 * np.log10(spec + 1e-10)


def normalize_to_unit(data: np.ndarray, vmin: float, vmax: float) -> np.ndarray:
    """Normalize data to [0, 1] range based on given bounds."""
    return np.clip((data - vmin) / (vmax - vmin), 0, 1)


def render_stereo_spectrogram(
    output_path: str,
    left: np.ndarray,
    right: np.ndarray,
    sample_rate: int,
    freq_max: float = 4000.0,
    nfft: int = 2048,
    noverlap: int = 1536,
    db_min: float = -95.0,
    db_max: float = -25.0,
):
    """
    Render a stereo spectrogram with additive color blending.
    
    Left channel is rendered in red, right channel in teal. Overlapping
    frequencies appear as mixed colors due to additive RGB blending.
    
    Args:
        output_path: Path for the output PNG file
        left: Left channel audio samples
        right: Right channel audio samples  
        sample_rate: Audio sample rate in Hz
        freq_max: Maximum frequency to display (Hz)
        nfft: FFT window size
        noverlap: Number of overlapping samples between windows
        db_min: Minimum dB level (maps to black)
        db_max: Maximum dB level (maps to full color)
    """
    # Compute spectrograms in dB scale
    spec_left = compute_spectrogram(left, sample_rate, nfft, noverlap)
    spec_right = compute_spectrogram(right, sample_rate, nfft, noverlap)
    
    # Normalize to [0, 1] for colormap application
    norm_left = normalize_to_unit(spec_left, db_min, db_max)
    norm_right = normalize_to_unit(spec_right, db_min, db_max)
    
    # Apply colormaps and extract RGB (discard alpha)
    rgb_left = make_colormap("red")(norm_left)[:, :, :3]
    rgb_right = make_colormap("teal")(norm_right)[:, :, :3]
    
    # Additive blend: overlapping signals combine naturally
    combined = np.clip(rgb_left + rgb_right, 0, 1)
    
    # Render final image
    fig, ax = plt.subplots(figsize=(16, 8), dpi=150)
    fig.patch.set_facecolor("black")
    ax.set_facecolor("black")
    
    duration = len(left) / sample_rate
    ax.imshow(
        combined,
        aspect="auto",
        origin="lower",
        extent=[0, duration, 0, sample_rate / 2],
        interpolation="bilinear",
    )
    
    ax.set_ylim(0, freq_max)
    ax.set_xlabel("Time (s)", color="white")
    ax.set_ylabel("Frequency (Hz)", color="white")
    ax.tick_params(colors="white")
    for spine in ax.spines.values():
        spine.set_color("white")
    
    plt.tight_layout()
    plt.savefig(output_path, facecolor="black", bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(
        description="Render a stereo spectrogram with color-coded channels"
    )
    parser.add_argument("wav", help="Input stereo WAV file")
    parser.add_argument("-o", "--output", help="Output PNG path (default: <input>_spectrogram.png)")
    parser.add_argument("--fmax", type=float, default=4000.0, help="Max frequency in Hz")
    parser.add_argument("--vmin", type=float, default=-95.0, help="Min dB level")
    parser.add_argument("--vmax", type=float, default=-25.0, help="Max dB level")
    args = parser.parse_args()

    output_path = args.output or args.wav.rsplit(".", 1)[0] + "_spectrogram.png"
    left, right, sample_rate = read_stereo_wav(args.wav)
    
    render_stereo_spectrogram(
        output_path, left, right, sample_rate,
        freq_max=args.fmax, db_min=args.vmin, db_max=args.vmax,
    )
    print(f"Saved to {output_path}")


if __name__ == "__main__":
    main()
