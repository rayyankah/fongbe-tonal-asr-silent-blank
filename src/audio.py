"""Audio loading: any format soundfile reads, mono, float32, resampled to 16 kHz."""
from __future__ import annotations

from math import gcd

import numpy as np

SR = 16000


def load_audio(path: str, sr: int = SR) -> np.ndarray:
    import soundfile as sf

    try:
        wav, file_sr = sf.read(path, dtype="float32", always_2d=True)
        wav = wav.mean(axis=1)
    except Exception:  # noqa: BLE001  (e.g. m4a/opus that libsndfile cannot read)
        import librosa

        wav, file_sr = librosa.load(path, sr=None, mono=True)
        wav = wav.astype(np.float32)
    if file_sr != sr:
        from scipy.signal import resample_poly

        g = gcd(int(file_sr), sr)
        wav = resample_poly(wav, sr // g, int(file_sr) // g).astype(np.float32)
    return wav
