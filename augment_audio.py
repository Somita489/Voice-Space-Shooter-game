"""
Audio data augmentation for keyword recordings (.wav)

Install:
    pip install librosa soundfile numpy

Usage:
    1. Put your 4 recordings in a folder called  input_audio/
    2. python augment_audio.py
    3. Augmented files appear in  augmented_audio/
"""

import os
import glob
import random

import numpy as np
import librosa
import soundfile as sf

# ----------------------------- CONFIG ---------------------------------
INPUT_DIR = "input_audio"
OUTPUT_DIR = "augmented_audio"
SR = 16000                 # target sample rate (16 kHz is standard for keyword spotting)
DURATION = 1.0             # seconds; every output is padded/cropped to this length (None = keep original)
AUGS_PER_FILE = 100        # how many augmented clips to create per original -> 4 x 100 = 400 clips
SEED = 42
# -----------------------------------------------------------------------

random.seed(SEED)
np.random.seed(SEED)


# --------------------------- Augmentations -----------------------------
def add_white_noise(y, snr_db=None):
    """Add Gaussian noise at a random signal-to-noise ratio (dB)."""
    if snr_db is None:
        snr_db = random.uniform(10, 30)
    signal_power = np.mean(y ** 2) + 1e-10
    noise_power = signal_power / (10 ** (snr_db / 10))
    noise = np.random.normal(0, np.sqrt(noise_power), len(y))
    return y + noise


def time_shift(y, max_shift=0.2):
    """Shift audio left/right by up to max_shift * length, padding with zeros."""
    shift = int(random.uniform(-max_shift, max_shift) * len(y))
    out = np.roll(y, shift)
    if shift > 0:
        out[:shift] = 0
    elif shift < 0:
        out[shift:] = 0
    return out


def time_stretch(y, rate=None):
    """Speed up / slow down without changing pitch."""
    if rate is None:
        rate = random.uniform(0.8, 1.2)
    return librosa.effects.time_stretch(y, rate=rate)


def pitch_shift(y, sr, n_steps=None):
    """Shift pitch by a number of semitones."""
    if n_steps is None:
        n_steps = random.uniform(-2, 2)
    return librosa.effects.pitch_shift(y, sr=sr, n_steps=n_steps)


def change_gain(y, low_db=-8, high_db=6):
    """Random volume change."""
    gain_db = random.uniform(low_db, high_db)
    return y * (10 ** (gain_db / 20))


def speed_change(y, factor=None):
    """Resample-style speed change (alters pitch AND tempo, like tape speed)."""
    if factor is None:
        factor = random.uniform(0.9, 1.1)
    idx = np.arange(0, len(y), factor)
    return np.interp(idx, np.arange(len(y)), y)


def time_mask(y, max_frac=0.1):
    """Silence a short random segment (SpecAugment-style, in the time domain)."""
    y = y.copy()
    mask_len = int(random.uniform(0.02, max_frac) * len(y))
    start = random.randint(0, max(0, len(y) - mask_len))
    y[start:start + mask_len] = 0
    return y


def random_lowpass_highpass(y, sr):
    """Simulate different microphones / rooms with a simple filter."""
    from scipy.signal import butter, lfilter
    if random.random() < 0.5:
        cutoff = random.uniform(3000, 7000)
        b, a = butter(4, cutoff / (sr / 2), btype="low")
    else:
        cutoff = random.uniform(100, 400)
        b, a = butter(4, cutoff / (sr / 2), btype="high")
    return lfilter(b, a, y)


def add_reverb(y, sr):
    """Cheap synthetic reverb using an exponentially decaying noise impulse response."""
    rt60 = random.uniform(0.1, 0.4)
    n = int(sr * rt60)
    ir = np.random.randn(n) * np.exp(-np.linspace(0, 6, n))
    ir /= np.max(np.abs(ir)) + 1e-10
    wet = np.convolve(y, ir)[:len(y)]
    wet /= np.max(np.abs(wet)) + 1e-10
    mix = random.uniform(0.1, 0.4)
    return (1 - mix) * y + mix * wet * np.max(np.abs(y))


# --------------------------- Helpers -----------------------------------
def fix_length(y, target_len):
    """Pad with zeros or crop so the clip has exactly target_len samples."""
    if len(y) > target_len:
        start = random.randint(0, len(y) - target_len)
        return y[start:start + target_len]
    return np.pad(y, (0, target_len - len(y)))


def normalize(y, peak=0.95):
    m = np.max(np.abs(y))
    return y if m == 0 else y / m * peak


def augment_once(y, sr):
    """Apply a random combination (2-4) of augmentations."""
    ops = [
        lambda x: add_white_noise(x),
        lambda x: time_shift(x),
        lambda x: time_stretch(x),
        lambda x: pitch_shift(x, sr),
        lambda x: change_gain(x),
        lambda x: speed_change(x),
        lambda x: time_mask(x),
        lambda x: random_lowpass_highpass(x, sr),
        lambda x: add_reverb(x, sr),
    ]
    chosen = random.sample(ops, k=random.randint(2, 4))
    for op in chosen:
        y = op(y)
    return y


# ----------------------------- Main ------------------------------------
def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    files = sorted(glob.glob(os.path.join(INPUT_DIR, "*.wav")))
    if not files:
        raise FileNotFoundError(f"No .wav files found in '{INPUT_DIR}/'")

    target_len = int(SR * DURATION) if DURATION else None

    for path in files:
        name = os.path.splitext(os.path.basename(path))[0]
        y, _ = librosa.load(path, sr=SR, mono=True)
        y, _ = librosa.effects.trim(y, top_db=25)  # remove leading/trailing silence

        # Save the clean original (fixed length) too
        orig = fix_length(y, target_len) if target_len else y
        sf.write(os.path.join(OUTPUT_DIR, f"{name}_orig.wav"), normalize(orig), SR)

        for i in range(AUGS_PER_FILE):
            aug = augment_once(y, SR)
            if target_len:
                aug = fix_length(aug, target_len)
            aug = normalize(aug)
            sf.write(os.path.join(OUTPUT_DIR, f"{name}_aug{i:03d}.wav"), aug, SR)

        print(f"{name}: wrote {AUGS_PER_FILE} augmented clips")

    print(f"\nDone. Output in '{OUTPUT_DIR}/'")


if __name__ == "__main__":
    main()