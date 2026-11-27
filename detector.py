"""Forensic detector for AI-generated (TTS / voice-conversion / vocoded) speech — NumPy/SciPy only.

Each signal is a pure function ``f(ctx) -> Signal`` that reads shared precomputations
(``Context``) and returns:
    value : raw measurement (physical unit documented per signal)
    score : evidence of AI in [0, 1]  (0 = real, 1 = AI, None = not applicable)

Signals and the literature they come from:
  * BANDWIDTH        brick-wall cutoff below Nyquist (TTS/vocoders trained at a lower rate, upsampled)
  * UPSAMPLE_PEAKS   periodic spectral peaks from transposed-conv upsampling layers
                     (vocoder / neural-codec fingerprints; Afchar et al. 2024, Sun et al. 2023)
  * HF_RATIO         high-band energy deficit (spectral bias of generators; WaveFake, Frank &
                     Schönherr 2021, found vocoders deviate mostly in the high frequencies)
  * BICOHERENCE      higher-order spectral correlations (AlBadawy, Lyu & Farid, CVPR-W 2019)
  * GLOBAL_VARIANCE  over-smoothing of the spectral envelope (Toda & Tokuda 2007)
  * NOISE_FLOOR      speech-to-silence dynamic range ("too clean" synthetic silence)
  * SILENCE_FLATNESS spectral flatness of the background noise (broadband sensor noise vs artefacts)
  * DIGITAL_SILENCE  runs of exact-zero samples (no ADC noise)
  * ENF              electric network frequency hum (50/60 Hz) — one-sided evidence of a real recording
  * F0_JITTER        pitch micro-variation (synthetic prosody is too smooth)
  * SHIMMER          amplitude micro-variation
  * METADATA         generator / recorder tags in the container
  * EDGE_SILENCE     leading+trailing silence — a KNOWN SHORTCUT (Müller et al., Interspeech 2021),
                     reported for diagnosis only (weight 0)
  * LENGTH_QUANT     sample count is a multiple of a vocoder hop size — container shortcut (weight 0)

Optimizations ("coding challenge" style):
  * float32 everywhere; at most ``MAX_SECONDS`` (central excerpt) are decoded and analysed;
  * LFCC baseline (Todisco et al.; the ASVspoof reference front-end) from the same spectrogram
    with a cached linear filterbank + DCT matrix (two matrix products);
  * one STFT per clip via a zero-copy ``sliding_window_view`` + batched ``rfft``; the power
    spectrogram, log-mel, VAD masks, F0 track and Welch PSD are computed ONCE and shared;
  * F0 from the autocorrelation of all frames at once (Wiener–Khinchin, one batched FFT);
  * bicoherence of all frequency pairs at once with precomputed (cached) index triplets;
  * run-length encoding of zero samples with ``np.diff`` (no Python loop over samples);
  * independent signals run in parallel (ThreadPool); batches of clips use a ProcessPool.
"""
from __future__ import annotations

import os
import re
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Callable

import numpy as np
import soundfile as sf
from numpy.lib.stride_tricks import sliding_window_view
from scipy import fft as sfft
from scipy import signal as ssig
from scipy.ndimage import median_filter

EPS = 1e-12
MAX_SECONDS = 30.0     # longest excerpt analysed (central part of the clip)
HOP_S = 0.010          # STFT hop (s): time-based so prosody measures are rate-independent
N_MELS = 40
MEL_FMAX = 8000.0      # common mel range for 16 kHz and 22.05 kHz material
FFT_WORKERS = -1       # scipy.fft threads; batch workers set 1 to avoid oversubscription

# Thresholds ("typically real" value, "typically AI" value) used by ramp().
# There is no reference threshold table for speech: "lit" = direction taken from the cited
# literature, "exp" = hypothesis of this experiment. Magnitudes are priors, NOT tuned on labels.
THRESHOLDS: dict[str, tuple[float, float, str]] = {
    "BANDWIDTH": (0.90, 0.75, "lit"),        # cutoff / Nyquist
    "UPSAMPLE_PEAKS": (1.5, 4.0, "lit"),     # comb excess (dB); pure noise gives ≈1 (max over factors)
    "HF_RATIO": (-30.0, -40.0, "lit"),       # E[0.75–0.97 Nyq] / E[1–4 kHz] (dB)
    "BICOHERENCE": (0.10, 0.20, "exp"),      # bias-corrected mean bicoherence
    "GLOBAL_VARIANCE": (8.0, 6.0, "lit"),    # mean temporal std of log-mel (dB)
    "NOISE_FLOOR": (50.0, 75.0, "exp"),      # speech level - silence level (dB)
    "SILENCE_FLATNESS": (0.35, 0.15, "exp"), # Wiener entropy of silence spectrum
    "DIGITAL_SILENCE": (0.0, 0.02, "exp"),   # fraction of samples in exact-zero runs
    "F0_JITTER": (15.0, 6.0, "lit"),         # median |Δ² log2 F0| (cents per 10 ms)
    "SHIMMER": (1.0, 0.5, "exp"),            # median |Δ² frame level| (dB per 10 ms)
}


def th(key: str) -> tuple[float, float]:
    return THRESHOLDS[key][:2]


# --------------------------------------------------------------------------- utilities
def ramp(v: float, real: float, ai: float) -> float:
    """Linearly maps ``v`` to [0,1]: ``real``→0, ``ai``→1 (works in both directions)."""
    if not np.isfinite(v):
        return 0.5
    return float(np.clip((v - real) / (ai - real), 0.0, 1.0))


def next_pow2(n: float) -> int:
    return 1 << int(np.ceil(np.log2(max(n, 2))))


@lru_cache(maxsize=8)
def hann(n: int) -> np.ndarray:
    return np.hanning(n + 2)[1:-1].astype(np.float32)


@lru_cache(maxsize=8)
def window_acf(n: int) -> np.ndarray:
    """Normalised autocorrelation of the analysis window (Boersma 1993 correction for F0)."""
    w = hann(n).astype(np.float64)
    a = sfft.irfft(np.abs(sfft.rfft(w, 2 * n)) ** 2)[:n]
    return (a / a[0]).astype(np.float32)


@lru_cache(maxsize=8)
def mel_filterbank(sr: int, n_fft: int, n_mels: int = N_MELS, fmin: float = 50.0,
                   fmax: float = MEL_FMAX) -> np.ndarray:
    """Triangular mel filterbank (n_mels, n_fft//2+1), HTK mel scale."""
    fmax = min(fmax, sr / 2)
    mel = lambda f: 2595.0 * np.log10(1.0 + f / 700.0)
    imel = lambda m: 700.0 * (10 ** (m / 2595.0) - 1.0)
    pts = imel(np.linspace(mel(fmin), mel(fmax), n_mels + 2))
    f = np.fft.rfftfreq(n_fft, 1 / sr)
    lo, mid, hi = pts[:-2, None], pts[1:-1, None], pts[2:, None]
    fb = np.maximum(0, np.minimum((f - lo) / (mid - lo), (hi - f) / (hi - mid)))
    return fb.astype(np.float32)


@lru_cache(maxsize=8)
def linear_filterbank(sr: int, n_fft: int, n_filters: int = 20) -> np.ndarray:
    """Triangular filters equally spaced on a LINEAR frequency axis (LFCC front-end)."""
    pts = np.linspace(0, sr / 2, n_filters + 2)
    f = np.fft.rfftfreq(n_fft, 1 / sr)
    lo, mid, hi = pts[:-2, None], pts[1:-1, None], pts[2:, None]
    return np.maximum(0, np.minimum((f - lo) / (mid - lo), (hi - f) / (hi - mid))).astype(np.float32)


@lru_cache(maxsize=4)
def dct2_matrix(n: int) -> np.ndarray:
    k = np.arange(n)
    m = np.cos(np.pi * k[:, None] * (2 * k[None, :] + 1) / (2 * n)) * np.sqrt(2 / n)
    m[0] /= np.sqrt(2)
    return m.astype(np.float32)


@lru_cache(maxsize=4)
def bispectrum_triplets(n_bins: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """All (f1, f2, f1+f2) with 1 ≤ f2 ≤ f1, f1+f2 < n_bins (non-redundant bispectrum region)."""
    f1, f2 = np.meshgrid(np.arange(1, n_bins), np.arange(1, n_bins), indexing="ij")
    keep = (f2 <= f1) & (f1 + f2 < n_bins)
    return f1[keep], f2[keep], (f1 + f2)[keep]


def runs(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Start/end indices of the True runs of a boolean array (vectorised RLE)."""
    d = np.diff(np.concatenate(([0], mask.view(np.int8), [0])))
    return np.flatnonzero(d == 1), np.flatnonzero(d == -1)


# --------------------------------------------------------------------------- context
AI_KEYS = ("elevenlabs", "eleven labs", "openai", "tts", "text-to-speech", "text to speech",
           "resemble", "play.ht", "playht", "coqui", "xtts", "bark", "tortoise", "vall-e",
           "speechify", "murf", "wellsaid", "descript", "voicemod", "rvc", "so-vits",
           "synthesized", "synthetic voice", "ai voice", "cartesia", "azure neural", "polly")
DEVICE_KEYS = ("iphone", "android", "samsung", "pixel", "voice memo", "voice recorder",
               "zoom h", "tascam", "olympus", "sony ic recorder", "dictaphone", "whatsapp")
LOSSY = ("MP3", "OGG")
LOSSY_SUBTYPES = ("VORBIS", "OPUS", "MPEG_LAYER_I", "MPEG_LAYER_II", "MPEG_LAYER_III")


@dataclass
class Meta:
    fmt: str = ""
    subtype: str = ""
    sr: int = 0
    n_frames: int = 0
    channels: int = 1
    tags: dict = field(default_factory=dict)
    ai_markers: list[str] = field(default_factory=list)
    device_markers: list[str] = field(default_factory=list)
    cropped: bool = False

    @property
    def lossy(self) -> bool:
        return self.fmt in LOSSY or self.subtype in LOSSY_SUBTYPES

    @property
    def duration(self) -> float:
        return self.n_frames / self.sr if self.sr else 0.0


def read_meta(f: sf.SoundFile, path: str | Path) -> Meta:
    m = Meta(fmt=f.format, subtype=f.subtype, sr=f.samplerate, n_frames=f.frames, channels=f.channels)
    try:
        m.tags = {k: str(v) for k, v in f.copy_metadata().items() if v}
    except Exception:  # broken tags must not break the analysis
        pass
    with open(path, "rb") as fh:   # container header: RIFF INFO / ID3 / Vorbis comments
        head = fh.read(65536).decode("latin-1", "ignore").lower()
    text = " ".join([*m.tags.values(), head]).lower()
    m.ai_markers = sorted(k for k in AI_KEYS if re.search(rf"(?<![a-z]){re.escape(k)}(?![a-z])",
                                                          " ".join(m.tags.values()).lower()))
    m.ai_markers += sorted(k for k in ("elevenlabs", "openai", "resemble", "c2pa", "synthid")
                           if k in head and k not in m.ai_markers)
    m.device_markers = sorted(k for k in DEVICE_KEYS if k in text)
    return m


@dataclass
class Context:
    """Shared precomputations (done ONCE per clip, before going parallel)."""
    path: str
    meta: Meta
    sr: int
    x: np.ndarray              # (n,) float32 mono excerpt
    zero_frac: float           # fraction of samples inside exact-zero runs ≥ 2 ms
    n_fft: int
    hop: int
    power: np.ndarray          # (T, F) |STFT|² float32
    freqs: np.ndarray          # (F,) Hz
    frame_db: np.ndarray       # (T,) frame level (dB)
    speech: np.ndarray         # (T,) bool VAD
    silence: np.ndarray        # (T,) bool low-energy frames
    logmel: np.ndarray         # (T, N_MELS) dB
    f0: np.ndarray             # (T,) Hz, NaN where unvoiced
    psd_f: np.ndarray          # fine Welch PSD frequencies
    psd_db: np.ndarray         # fine Welch PSD (dB)
    lfcc: np.ndarray           # (60,) LFCC baseline embedding: mean, std, mean|Δ| of 20 LFCCs


def load_audio(path: str | Path, max_seconds: float = MAX_SECONDS) -> tuple[np.ndarray, Meta]:
    with sf.SoundFile(str(path)) as f:
        meta = read_meta(f, path)
        maxn = int(max_seconds * f.samplerate)
        if f.frames > maxn:
            f.seek((f.frames - maxn) // 2)
            meta.cropped = True
        x = f.read(min(f.frames, maxn), dtype="float32", always_2d=True)
    return np.ascontiguousarray(x.mean(axis=1)), meta


def build_context(path: str | Path, max_seconds: float = MAX_SECONDS) -> Context:
    x, meta = load_audio(path, max_seconds)
    sr = meta.sr
    starts, ends = runs(x == 0.0)
    long_runs = (ends - starts) >= max(1, int(0.002 * sr))
    zero_frac = float((ends - starts)[long_runs].sum() / max(len(x), 1))

    n_fft, hop = next_pow2(0.032 * sr), max(1, int(round(HOP_S * sr)))
    xp = np.pad(x, (n_fft // 2, n_fft // 2)) if len(x) >= n_fft // 2 else np.pad(x, (n_fft, n_fft))
    frames = sliding_window_view(xp, n_fft)[::hop] * hann(n_fft)          # (T, n_fft)
    spec = sfft.rfft(frames, axis=1, workers=FFT_WORKERS)
    power = (spec.real ** 2 + spec.imag ** 2).astype(np.float32)
    freqs = np.fft.rfftfreq(n_fft, 1 / sr).astype(np.float32)
    frame_db = (10 * np.log10(power.mean(axis=1) + EPS)).astype(np.float32)

    ref = np.percentile(frame_db, 95)
    speech = frame_db > ref - 25.0
    silence = frame_db < ref - 40.0

    logmel = (10 * np.log10(power @ mel_filterbank(sr, n_fft).T + EPS)).astype(np.float32)

    # F0: normalised ACF of every frame at once (Wiener–Khinchin), Boersma window correction
    f0 = np.full(len(frame_db), np.nan, dtype=np.float32)
    idx = np.flatnonzero(speech)
    if idx.size:
        acf = sfft.irfft(np.abs(sfft.rfft(frames[idx], 2 * n_fft, axis=1, workers=FFT_WORKERS)) ** 2,
                         axis=1, workers=FFT_WORKERS)[:, :n_fft]
        acf = acf / (acf[:, :1] + EPS) / np.maximum(window_acf(n_fft), 1e-3)
        lmin, lmax = int(sr / 400), min(int(sr / 70), n_fft // 2)
        seg = acf[:, lmin:lmax]
        k = seg.argmax(axis=1)
        peak = seg[np.arange(len(k)), k]
        km, kp = np.clip(k - 1, 0, seg.shape[1] - 1), np.clip(k + 1, 0, seg.shape[1] - 1)
        a, b, c = seg[np.arange(len(k)), km], peak, seg[np.arange(len(k)), kp]
        den = a - 2 * b + c
        frac = np.divide(0.5 * (a - c), den, out=np.zeros_like(den), where=np.abs(den) > EPS)
        lag = lmin + k + np.clip(frac, -0.5, 0.5)
        voiced = (peak > 0.45) & (peak < 1.05)
        f0[idx[voiced]] = sr / lag[voiced]

    nps = min(next_pow2(sr / 4), max(256, 1 << int(np.log2(max(len(x), 256)))))
    psd_f, psd = ssig.welch(x, sr, window="hann", nperseg=nps, noverlap=nps // 2)
    psd_db = (10 * np.log10(psd + 1e-20)).astype(np.float32)

    cc = np.log(power[speech] @ linear_filterbank(sr, n_fft).T + 1e-10) @ dct2_matrix(20).T
    if len(cc) < 3:
        lfcc = np.full(60, np.nan, dtype=np.float32)
    else:
        lfcc = np.concatenate([cc.mean(0), cc.std(0), np.abs(np.diff(cc, axis=0)).mean(0)]).astype(np.float32)
    return Context(str(path), meta, sr, x, zero_frac, n_fft, hop, power, freqs, frame_db, speech,
                   silence, logmel, f0, psd_f.astype(np.float32), psd_db, lfcc)


# --------------------------------------------------------------------------- signals
@dataclass
class Signal:
    name: str
    value: float
    score: float | None
    detail: dict = field(default_factory=dict)


def bandwidth(c: Context, win_hz: float = 250.0, drop_db: float = 15.0) -> Signal:
    """Location of the steepest spectral drop (≥ ``drop_db`` within ``win_hz``) relative to Nyquist.

    Real recordings: only the ADC anti-alias filter, right below Nyquist (≈0.9–0.98).
    Upsampled TTS/vocoder output: a brick wall at the model's native Nyquist (e.g. 0.5–0.75).
    """
    nyq = c.sr / 2
    df = c.psd_f[1] - c.psd_f[0]
    sm = median_filter(c.psd_db, size=max(3, int(100 / df) | 1), mode="nearest")
    w = max(1, int(win_hz / df))
    drop = sm[:-w] - sm[w:]                               # dB lost over the next win_hz
    lo = int(0.25 * nyq / df)
    hi = len(drop) - int(0.01 * nyq / df)
    seg = drop[lo:hi]
    if seg.size == 0:
        return Signal("bandwidth", np.nan, None)
    k = int(seg.argmax())
    v = float((c.psd_f[lo + k] + win_hz / 2) / nyq) if seg[k] >= drop_db else 1.0
    score = None if c.meta.lossy else ramp(v, *th("BANDWIDTH"))
    return Signal("bandwidth", v, score, {"max_drop_db": float(seg[k]), "lossy_input": c.meta.lossy})


def upsample_peaks(c: Context, factors=(8, 16, 32, 64, 128, 256)) -> Signal:
    """Comb of spectral peaks at multiples of sr/k left by upsampling layers (vocoders/codecs).

    The fine Welch PSD is detrended with a median filter; for each candidate factor k the
    residual at m·sr/k (peak) is compared with the residual half-way between multiples.
    Value = max over k of median(peak) - median(off-peak) in dB.
    """
    f, db = c.psd_f, c.psd_db
    df = f[1] - f[0]
    resid = db - median_filter(db, size=max(5, int(60 / df) | 1), mode="nearest")
    nyq = c.sr / 2
    excess = {}
    for k in factors:
        period = c.sr / k
        if period < 6 * df:                               # comb not resolvable at this resolution
            continue
        m = np.arange(1, int(nyq / period) + 1)
        on = m * period
        on = on[(on > 60) & (on < 0.97 * nyq)]
        off = on - period / 2
        if on.size < 4:
            continue
        b_on, b_off = np.rint(on / df).astype(int), np.rint(off / df).astype(int)
        nb = np.stack([resid[np.clip(b_on + d, 0, len(resid) - 1)] for d in (-1, 0, 1)]).max(axis=0)
        excess[k] = float(np.median(nb) - np.median(resid[b_off]))
    if not excess:
        return Signal("upsample_peaks", np.nan, None)
    best = max(excess, key=excess.get)
    v = excess[best]
    score = None if c.meta.lossy else ramp(v, *th("UPSAMPLE_PEAKS"))
    return Signal("upsample_peaks", v, score, {"excess_db": excess, "best_factor": best,
                                              "lossy_input": c.meta.lossy})


def hf_ratio(c: Context) -> Signal:
    """Energy of the top band [0.75, 0.97]·Nyquist relative to the 1–4 kHz speech band (dB)."""
    nyq = c.sr / 2
    lin = 10 ** (c.psd_db.astype(np.float64) / 10)
    top = (c.psd_f >= 0.75 * nyq) & (c.psd_f <= 0.97 * nyq)
    ref = (c.psd_f >= 1000) & (c.psd_f <= 4000)
    if not top.any() or not ref.any():
        return Signal("HF_ratio", np.nan, None)
    v = float(10 * np.log10(lin[top].mean() / (lin[ref].mean() + 1e-30) + 1e-30))
    score = None if c.meta.lossy else ramp(v, *th("HF_RATIO"))
    return Signal("HF_ratio", v, score, {"band_hz": (0.75 * nyq, 0.97 * nyq)})


def _bicoherence(x: np.ndarray, n: int = 256, max_frames: int = 400):
    """Bicoherence of every (f1, f2) pair in 0 – sr/4 over speech frames (one batched FFT)."""
    if len(x) < 4 * n:
        return None
    fr = sliding_window_view(x, n)[:: n // 2]
    lvl = 10 * np.log10((fr * fr).mean(axis=1) + EPS)
    fr = fr[lvl > np.percentile(lvl, 95) - 25]           # speech frames
    if len(fr) > max_frames:
        fr = fr[np.linspace(0, len(fr) - 1, max_frames).astype(int)]
    if len(fr) < 16:
        return None
    X = sfft.rfft((fr - fr.mean(axis=1, keepdims=True)) * hann(n), axis=1, workers=FFT_WORKERS)
    X = X / (np.abs(X) + EPS) ** 0.5                      # partial whitening: tame the spectral tilt
    i, j, k = bispectrum_triplets(n // 4)
    p = X[:, i] * X[:, j]
    trip = (p * np.conj(X[:, k])).mean(axis=0)
    den = np.sqrt((np.abs(p) ** 2).mean(axis=0) * (np.abs(X[:, k]) ** 2).mean(axis=0)) + EPS
    return np.abs(trip) / den, np.angle(trip), len(fr), (i, j)


def bicoherence_matrix(x: np.ndarray, n: int = 256) -> np.ndarray:
    """(n/4, n/4) bicoherence map (NaN outside the non-redundant region), for plotting."""
    out = _bicoherence(x, n)
    m = np.full((n // 4, n // 4), np.nan)
    if out is not None:
        b, _, _, (i, j) = out
        m[i, j] = b
    return m


def bicoherence(c: Context, n: int = 256) -> Signal:
    """Mean bicoherence magnitude over the non-redundant region (0 – sr/4), speech frames only.

    b(f1,f2) = |E[X1 X2 X3*]| / sqrt(E|X1 X2|² E|X3|²). The estimator's bias for independent
    phases, ≈ sqrt(pi / 4T), is subtracted so clips of different length are comparable.
    """
    out = _bicoherence(c.x, n)
    if out is None:
        return Signal("bicoherence", np.nan, None)
    b, phase, T, _ = out
    v = float(b.mean() - np.sqrt(np.pi / (4 * T)))
    return Signal("bicoherence", v, ramp(v, *th("BICOHERENCE")),
                  {"frames": T, "bic_std": float(b.std()),
                   "phase_concentration": float(np.abs(np.exp(1j * phase).mean()))})


def global_variance(c: Context) -> Signal:
    """Mean over mel bands of the temporal std of log-mel energy in speech frames (dB).

    Statistical/neural TTS over-smooths spectral trajectories → reduced global variance.
    """
    lm = c.logmel[c.speech]
    if len(lm) < 20:
        return Signal("global_variance", np.nan, None)
    gv = lm.std(axis=0)
    v = float(gv.mean())
    return Signal("global_variance", v, ramp(v, *th("GLOBAL_VARIANCE")), {"gv_per_band": gv.tolist()})


def noise_floor(c: Context) -> Signal:
    """Dynamic range between speech and silence frames (dB). Synthetic silence is 'too clean'."""
    if c.silence.sum() < 5 or c.speech.sum() < 5:
        return Signal("noise_floor", np.nan, None, {"silence_frames": int(c.silence.sum())})
    sil = np.maximum(c.frame_db[c.silence], -120.0)
    v = float(np.median(c.frame_db[c.speech]) - np.median(sil))
    return Signal("noise_floor", v, ramp(v, *th("NOISE_FLOOR")),
                  {"silence_db": float(np.median(sil)), "silence_frames": int(c.silence.sum())})


def silence_flatness(c: Context) -> Signal:
    """Spectral flatness (Wiener entropy) of the averaged silence spectrum above 100 Hz."""
    if c.silence.sum() < 5:
        return Signal("silence_flatness", np.nan, None)
    s = c.power[c.silence][:, c.freqs > 100].mean(axis=0).astype(np.float64)
    if s.mean() < 1e-14:                                   # digital silence: no noise to analyse
        return Signal("silence_flatness", np.nan, None, {"digital": True})
    v = float(np.exp(np.log(s + 1e-20).mean()) / (s.mean() + 1e-20))
    return Signal("silence_flatness", v, ramp(v, *th("SILENCE_FLATNESS")))


def digital_silence(c: Context) -> Signal:
    """Fraction of samples inside runs of exact zeros (≥ 2 ms). An ADC always records noise."""
    v = c.zero_frac
    return Signal("digital_silence", v, ramp(v, *th("DIGITAL_SILENCE")))


def enf(c: Context) -> Signal:
    """Electric network frequency hum at 50 or 60 Hz: narrow peak vs a 10–25 Hz-away ring.

    One-sided: a clear hum (≥ 6 dB) is evidence of a real recording (score 0); no hum is
    uninformative (score None) because clean studios and denoisers remove it too.
    """
    f, db = c.psd_f, c.psd_db
    out = {}
    for base in (50.0, 60.0):
        near = np.abs(f - base) <= 2.0
        ring = (np.abs(f - base) <= 25.0) & (np.abs(f - base) > 10.0)   # outside the Hann main lobe
        if near.any() and ring.sum() >= 3:
            out[base] = float(db[near].max() - np.median(db[ring]))
    if not out:
        return Signal("ENF", np.nan, None)
    base = max(out, key=out.get)
    v = out[base]
    return Signal("ENF", v, 0.0 if v >= 6.0 else None, {"base_hz": base, "excess_db": out})


def _second_diff_in_runs(v: np.ndarray, min_len: int = 5) -> np.ndarray:
    ok = np.isfinite(v)
    s, e = runs(ok)
    keep = (e - s) >= min_len
    if not keep.any():
        return np.empty(0)
    return np.concatenate([np.diff(v[a:b], 2) for a, b in zip(s[keep], e[keep])])


def f0_jitter(c: Context) -> Signal:
    """Pitch micro-variation: median |Δ² log2 F0| inside voiced runs (cents per 10 ms).

    The second difference removes intonation (slow, linear trends); octave errors are discarded.
    """
    cents = 1200 * np.log2(c.f0)
    d2 = np.abs(_second_diff_in_runs(cents))
    d2 = d2[d2 < 300]
    if d2.size < 20:
        return Signal("F0_jitter", np.nan, None, {"n": int(d2.size)})
    v = float(np.median(d2))
    return Signal("F0_jitter", v, ramp(v, *th("F0_JITTER")),
                  {"n": int(d2.size), "voiced_frac": float(np.isfinite(c.f0).mean())})


def shimmer(c: Context) -> Signal:
    """Amplitude micro-variation: median |Δ² frame level| inside voiced runs (dB per 10 ms)."""
    lvl = np.where(np.isfinite(c.f0), c.frame_db, np.nan)
    d2 = np.abs(_second_diff_in_runs(lvl))
    if d2.size < 20:
        return Signal("shimmer", np.nan, None)
    v = float(np.median(d2))
    return Signal("shimmer", v, ramp(v, *th("SHIMMER")), {"n": int(d2.size)})


def metadata(c: Context) -> Signal:
    m = c.meta
    if m.ai_markers:
        return Signal("metadata", 1.0, 1.0, {"ai_markers": m.ai_markers, "tags": m.tags})
    if m.device_markers:
        return Signal("metadata", 0.0, 0.1, {"device_markers": m.device_markers, "tags": m.tags})
    return Signal("metadata", 0.5, None, {"tags": m.tags, "format": f"{m.fmt}/{m.subtype}"})


def edge_silence(c: Context) -> Signal:
    """Leading + trailing non-speech duration (s). Known dataset shortcut — diagnostic only."""
    if c.meta.cropped or not c.speech.any():
        return Signal("edge_silence", np.nan, None)
    idx = np.flatnonzero(c.speech)
    v = float((idx[0] + (len(c.speech) - 1 - idx[-1])) * c.hop / c.sr)
    return Signal("edge_silence", v, None, {"lead_s": float(idx[0] * c.hop / c.sr)})


def length_quant(c: Context, hops=(120, 128, 160, 200, 240, 256, 275, 300, 320, 400, 480, 512, 600)) -> Signal:
    """Largest typical vocoder hop size that divides the sample count (0 if none). Diagnostic."""
    n = c.meta.n_frames
    div = [h for h in hops if n % h == 0]
    return Signal("length_quant", float(max(div) if div else 0), None, {"n_samples": n})


# --------------------------------------------------------------------------- verdict
SIGNALS: dict[str, tuple[Callable[[Context], Signal], str, float]] = {
    # name: (function, group, base weight)
    "BANDWIDTH": (bandwidth, "spectral", 1.0),
    "UPSAMPLE_PEAKS": (upsample_peaks, "spectral", 1.2),
    "HF_RATIO": (hf_ratio, "spectral", 0.8),
    "BICOHERENCE": (bicoherence, "spectral", 0.8),
    "GLOBAL_VARIANCE": (global_variance, "spectral", 1.0),
    "NOISE_FLOOR": (noise_floor, "noise", 0.8),
    "SILENCE_FLATNESS": (silence_flatness, "noise", 0.6),
    "DIGITAL_SILENCE": (digital_silence, "noise", 0.8),
    "ENF": (enf, "noise", 1.0),
    "F0_JITTER": (f0_jitter, "prosody", 0.7),
    "SHIMMER": (shimmer, "prosody", 0.5),
    "METADATA": (metadata, "metadata", 2.0),
    "EDGE_SILENCE": (edge_silence, "shortcut", 0.0),
    "LENGTH_QUANT": (length_quant, "shortcut", 0.0),
}
SHORTCUTS = [k for k, v in SIGNALS.items() if v[1] == "shortcut"]


def weights_for(meta: Meta, use_metadata: bool = True) -> dict[str, float]:
    """Base weights; lossy input (MP3/Opus) already disables BANDWIDTH/UPSAMPLE_PEAKS scores."""
    w = {k: v[2] for k, v in SIGNALS.items()}
    if meta.lossy:                 # codecs smear micro-structure: trust prosody/noise less too
        for k in ("BICOHERENCE", "SILENCE_FLATNESS", "SHIMMER"):
            w[k] *= 0.5
    if meta.ai_markers:
        w["METADATA"] = 10.0       # an explicit generator tag is practically conclusive
    if not use_metadata:
        w["METADATA"] = 0.0
    return w


@dataclass
class Result:
    path: str
    verdict: str
    score: float
    confidence: float
    signals: dict[str, Signal]
    weights: dict[str, float]
    timings: dict[str, float]
    lossy: bool
    lfcc: np.ndarray = field(default_factory=lambda: np.full(60, np.nan))
    calibrated: bool = False

    def row(self) -> dict:
        d = {"path": self.path, "verdict": self.verdict, "score": self.score,
             "confidence": self.confidence, "lossy": self.lossy}
        for k, s in self.signals.items():
            d[f"{k}_value"] = s.value
            d[f"{k}_score"] = s.score
        d["time_total_ms"] = self.timings.get("total", np.nan) * 1e3
        return d


def combine(signals: dict[str, Signal], weights: dict[str, float],
            lo: float = 0.42, hi: float = 0.58) -> tuple[str, float, float]:
    """Weighted mean of the applicable scores + an 'Inconclusive' band."""
    num = den = 0.0
    for k, s in signals.items():
        if s.score is None or weights.get(k, 0) <= 0:
            continue
        num += weights[k] * s.score
        den += weights[k]
    score = num / den if den else 0.5
    verdict = "AI" if score >= hi else "Real" if score <= lo else "Inconclusive"
    return verdict, float(score), float(min(1.0, abs(score - 0.5) * 2))


FEATURES = list(SIGNALS)


def feature_vector(r: Result) -> np.ndarray:
    """Raw signal values (NaN = not applicable) for the calibrator."""
    return np.asarray([r.signals[k].value for k in FEATURES], dtype=np.float64)


class Logistic:
    """L2 logistic regression in pure NumPy (Newton/IRLS) with median imputation + standardisation."""

    def __init__(self, l2: float = 1.0):
        self.l2 = l2

    def _design(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        X = np.where(np.isfinite(X), X, self.med_)
        return np.c_[np.ones(len(X)), (X - self.mu_) / self.sd_]

    def fit(self, X: np.ndarray, y: np.ndarray, iters: int = 50):
        X = np.asarray(X, dtype=np.float64)
        with np.errstate(all="ignore"):
            med = np.nanmedian(np.where(np.isfinite(X), X, np.nan), axis=0)
        self.med_ = np.where(np.isfinite(med), med, 0.0)
        Xf = np.where(np.isfinite(X), X, self.med_)
        self.mu_, self.sd_ = Xf.mean(0), Xf.std(0) + 1e-9
        A = self._design(X)
        y = np.asarray(y, dtype=np.float64)
        w = np.zeros(A.shape[1])
        reg = np.eye(A.shape[1]) * self.l2
        reg[0, 0] = 0.0                      # do not regularise the intercept
        for _ in range(iters):
            p = 1 / (1 + np.exp(-np.clip(A @ w, -30, 30)))
            g = A.T @ (p - y) + reg @ w
            H = (A * (p * (1 - p))[:, None]).T @ A + reg
            step = np.linalg.solve(H, g)
            w -= step
            if np.abs(step).max() < 1e-8:
                break
        self.w_ = w
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return 1 / (1 + np.exp(-np.clip(self._design(np.atleast_2d(X)) @ self.w_, -30, 30)))


class Calibrator(Logistic):
    """Logistic regression on the raw values of selected signals (default: all but shortcuts).

    Learns the weight AND direction of each signal from labelled examples; replaces the fixed
    verdict thresholds when passed to ``analyze(..., calibrator=cal)``.
    """

    def __init__(self, features: list[str] | None = None, l2: float = 1.0):
        super().__init__(l2)
        self.features = list(features or [k for k in FEATURES if k not in SHORTCUTS])
        self.idx = [FEATURES.index(f) for f in self.features]

    def fit(self, X: np.ndarray, y: np.ndarray, iters: int = 50) -> "Calibrator":
        return super().fit(np.asarray(X, dtype=np.float64)[:, self.idx], y, iters)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return super().predict_proba(np.atleast_2d(np.asarray(X, dtype=np.float64))[:, self.idx])

    def coef(self) -> dict[str, float]:
        return dict(zip(self.features, self.w_[1:].tolist()))

    def save(self, path: str | Path) -> None:
        import json
        Path(path).write_text(json.dumps({"features": self.features, "l2": self.l2,
                                          **{k: getattr(self, k).tolist() for k in
                                             ("med_", "mu_", "sd_", "w_")}}, indent=1))

    @classmethod
    def load(cls, path: str | Path) -> "Calibrator":
        import json
        d = json.loads(Path(path).read_text())
        c = cls(d["features"], d["l2"])
        for k in ("med_", "mu_", "sd_", "w_"):
            setattr(c, k, np.asarray(d[k]))
        return c


def _run_one(name: str, ctx: Context) -> tuple[str, Signal, float]:
    t = time.perf_counter()
    fn = SIGNALS[name][0]
    try:
        s = fn(ctx)
    except Exception as e:  # a failing signal becomes "not applicable" instead of breaking the verdict
        s = Signal(fn.__name__, np.nan, None, {"error": repr(e)})
    return name, s, time.perf_counter() - t


def analyze(path: str | Path, parallel: bool = True, use_metadata: bool = True,
            max_workers: int | None = None, max_seconds: float = MAX_SECONDS,
            thresholds: tuple[float, float] = (0.42, 0.58),
            calibrator: Calibrator | None = None) -> Result:
    t0 = time.perf_counter()
    ctx = build_context(path, max_seconds)
    t_ctx = time.perf_counter() - t0
    names = list(SIGNALS)
    if parallel:
        with ThreadPoolExecutor(max_workers=max_workers or min(8, len(names))) as ex:
            out = list(ex.map(lambda n: _run_one(n, ctx), names))
    else:
        out = [_run_one(n, ctx) for n in names]
    sigs = {n: s for n, s, _ in out}
    timings = {n: dt for n, _, dt in out}
    timings["context"] = t_ctx
    w = weights_for(ctx.meta, use_metadata)
    verdict, score, conf = combine(sigs, w, *thresholds)
    res = Result(str(path), verdict, score, conf, sigs, w, timings, ctx.meta.lossy, ctx.lfcc)
    if calibrator is not None:
        res.score = float(calibrator.predict_proba(feature_vector(res))[0])
        if ctx.meta.ai_markers and use_metadata:   # a declared generator stays conclusive
            res.score = max(res.score, 0.99)
        lo, hi = thresholds
        res.verdict = "AI" if res.score >= hi else "Real" if res.score <= lo else "Inconclusive"
        res.confidence = min(1.0, abs(res.score - 0.5) * 2)
        res.calibrated = True
    timings["total"] = time.perf_counter() - t0
    return res


def _batch_worker(args) -> Result:
    global FFT_WORKERS
    FFT_WORKERS = 1                # one process per core already saturates the CPU
    path, use_metadata, max_seconds = args
    return analyze(path, parallel=False, use_metadata=use_metadata, max_seconds=max_seconds)


def analyze_batch(paths: list[str | Path], workers: int | None = None,
                  use_metadata: bool = True, max_seconds: float = MAX_SECONDS) -> list[Result]:
    """Parallelises ACROSS clips (processes); within each clip the signals run
    sequentially to avoid CPU oversubscription."""
    workers = workers or max(1, (os.cpu_count() or 2) - 1)
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    jobs = [(str(p), use_metadata, max_seconds) for p in paths]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(_batch_worker, jobs, chunksize=4))


def explain(r: Result) -> str:
    lines = [f"{Path(r.path).name}: {r.verdict}  (AI score={r.score:.2f}, confidence={r.confidence:.2f}"
             f"{', lossy input' if r.lossy else ''}"
             f"{', calibrator verdict' if r.calibrated else ', rule-based'})"]
    for k, s in r.signals.items():
        sc = "  n/a" if s.score is None else f"{s.score:5.2f}"
        lines.append(f"  {k:<17}{s.name:<18} value={s.value:>9.4f}  score={sc}  weight={r.weights[k]:.2f}")
    return "\n".join(lines)


if __name__ == "__main__":
    import sys
    for p in sys.argv[1:]:
        print(explain(analyze(p)))
