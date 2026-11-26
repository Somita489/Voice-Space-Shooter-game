import numpy as np
import soundfile as sf
from scipy.fft import rfft, dct
from scipy.signal import resample_poly

sample_rate = 16000
frame_size = 400  # 25 ms
hop_size = 160   # 10 ms
n_fft = 512
n_mel = 26
n_mfcc = 13

def frame_signal(signal):
    if len(signal) < frame_size:
        signal = np.pad(signal, (0, frame_size - len(signal)))
    n_frames = 1 + (len(signal) - frame_size) // hop_size
    idx = (np.arange(frame_size)[None, :]
           + hop_size * np.arange(n_frames)[:, None])
    return signal[idx] 

def apply_hamming(frames):
    window = np.hamming(frame_size)
    return frames * window

def calculate_power_spectrum(frames):
    spectrum = rfft(frames, n=n_fft, axis=1)
    return np.abs(spectrum) ** 2

def hz_to_mel(frequency):
    return 2595 * np.log10(1 + frequency / 700)

def mel_to_hz(mel):
    return 700 * (10 ** (mel / 2595) - 1)

def create_mel_filterbank():
    low_mel = hz_to_mel(0)
    high_mel = hz_to_mel(sample_rate / 2)
    mel_points = np.linspace(low_mel, high_mel, n_mel + 2)  # Fixed typo here
    hz_points = mel_to_hz(mel_points)
    frequencies = np.linspace(0, sample_rate / 2, n_fft // 2 + 1)
    filterbank = np.zeros((n_mel, len(frequencies)))
    
    for m in range(n_mel):
        left = hz_points[m]
        center = hz_points[m + 1]
        right = hz_points[m + 2]
        left_slope = (frequencies - left) / (center - left)
        right_slope = (right - frequencies) / (right - center)
        filterbank[m] = np.maximum(0, np.minimum(left_slope, right_slope))
        
    return filterbank

def apply_mel_filters(power_spectrum, filterbank):
    return np.dot(power_spectrum, filterbank.T)

def apply_log(mel_energy):
    return np.log(mel_energy + 1e-10)

def calculate_mfcc(log_mel_energy):
    mfcc = dct(log_mel_energy, type=2, axis=1, norm="ortho")
    return mfcc[:, :n_mfcc]

# Execution
# audio, sr = sf.read("left.wav")
# if audio.ndim == 2:
#     audio = np.mean(audio, axis=1)

# audio = resample_poly(audio, sample_rate, sr)
# sr = sample_rate

_FILTERBANK = create_mel_filterbank()

def extract_mfcc(audio, sr=None):
    frames = frame_signal(audio)
    windowed_frames = apply_hamming(frames)
    power_spectrum = calculate_power_spectrum(windowed_frames)
    log_mel_energy = apply_log(apply_mel_filters(power_spectrum, _FILTERBANK))
    mfcc = calculate_mfcc(log_mel_energy)   # (98, 13)
    return mfcc