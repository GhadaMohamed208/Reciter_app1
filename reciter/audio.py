"""Audio decoding, validation, segmentation and Mel features.

to_mel() and segments() reproduce to_mel (notebook cell 13) and segs_of
(cell 21). denoise() is optional and was NOT part of training.
"""
import io
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
from scipy.signal import butter, istft, sosfiltfilt, stft

from . import config as C
from .i18n import tr


class AudioError(ValueError):
    """A problem the user can understand and fix. `key` indexes reciter.i18n."""

    def __init__(self, key):
        self.key = key
        super().__init__(tr(key, "en"))


def load_audio(data: bytes, filename: str) -> np.ndarray:
    """Decode WAV/MP3 bytes to mono float32 at 16 kHz."""
    ext = Path(filename).suffix.lower()
    if ext not in (".wav", ".mp3"):
        raise AudioError("e_type")
    if not data:
        raise AudioError("e_empty")
    if len(data) > C.MAX_FILE_MB * 1024 * 1024:
        raise AudioError("e_size")
    try:
        with sf.SoundFile(io.BytesIO(data)) as f:
            if f.format not in ("WAV", "WAVEX", "RF64", "MP3", "MPEG"):
                raise AudioError("e_mismatch")
            if f.frames / f.samplerate > C.MAX_AUDIO_SEC:
                raise AudioError("e_long")
            y = f.read(dtype="float32", always_2d=True)
            sr = f.samplerate
    except AudioError:
        raise
    except Exception as e:
        raise AudioError("e_decode") from e
    y = y.mean(axis=1)
    if not np.isfinite(y).all():
        raise AudioError("e_samples")
    if sr != C.SR:
        y = librosa.resample(y, orig_sr=sr, target_sr=C.SR)
    if len(y) < C.MIN_AUDIO_SEC * C.SR:
        raise AudioError("e_short")
    if rms_db(y) < C.SILENCE_DBFS:
        raise AudioError("e_silent")
    return y.astype(np.float32)


def rms_db(y: np.ndarray) -> float:
    return float(20 * np.log10(np.sqrt(np.mean(np.square(y, dtype=np.float64))) + 1e-12))


def denoise(y: np.ndarray, strength: float = 1.5) -> np.ndarray:
    """60 Hz high-pass plus gentle spectral subtraction for steady background noise."""
    y = sosfiltfilt(butter(4, 60, "highpass", fs=C.SR, output="sos"), y)
    _, _, Z = stft(y, fs=C.SR, nperseg=1024, noverlap=768)
    mag = np.abs(Z)
    noise = np.percentile(mag, 10, axis=1, keepdims=True)
    gain = np.clip(1 - strength * noise / (mag + 1e-10), 0.1, 1.0)
    _, out = istft(Z * gain, fs=C.SR, nperseg=1024, noverlap=768)
    return out[: len(y)].astype(np.float32)


def segments(y: np.ndarray):
    """Non-overlapping 4 s windows; a tail shorter than 2 s is dropped.

    Returns [(start_sec, samples)]. A recording under 2 s is returned whole and
    unpadded, as in the notebook's short-audio experiment (cell 18).
    """
    if len(y) < C.MIN_SEG_SEC * C.SR:
        return [(0.0, y)]
    out = []
    for st in range(0, len(y), C.SEG_LEN):
        sg = y[st:st + C.SEG_LEN]
        if len(sg) < C.MIN_SEG_SEC * C.SR:
            break
        if len(sg) < C.SEG_LEN:
            sg = np.pad(sg, (0, C.SEG_LEN - len(sg)))
        out.append((st / C.SR, sg))
    return out


def voiced(segs):
    """Drop silent or near-silent segments (long YouTube intros and pauses)."""
    levels = [rms_db(s) for _, s in segs]
    floor = max(C.SILENCE_DBFS, max(levels) - C.SILENCE_REL_DB)
    return [s for s, lv in zip(segs, levels) if lv >= floor]


def to_mel(segment: np.ndarray) -> np.ndarray:
    mel = librosa.feature.melspectrogram(
        y=segment, sr=C.SR, n_fft=C.N_FFT, hop_length=C.HOP_LENGTH, n_mels=C.N_MELS)
    return librosa.power_to_db(mel, ref=np.max).astype(np.float16)
