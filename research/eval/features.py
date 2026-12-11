"""Acoustic features for reference-based metrics: WORLD F0 / spectral envelope, mel-cepstrum, DTW.

Mel-cepstrum: SPTK-style ``mcep`` approximated by frequency warping (first-order all-pass,
alpha = 0.42 for 16 kHz) of the WORLD log spectral envelope followed by a real cepstrum; the
coefficients m >= 1 are doubled so they follow SPTK's one-sided convention
log|H(e^jw~)| = c(0) + sum_m c(m) cos(m w~). With that convention

    MCD [dB] = (10 / ln 10) * sqrt(2 * sum_{m=1..24} (c_ref(m) - c_syn(m))^2),   c(0) excluded,

averaged over the DTW-aligned frame pairs whose *reference* frame is speech (frame energy within
SPEECH_RANGE_DB of the utterance maximum), so pauses dominated by the noise floor do not dominate
the score (Kubichek 1993; the usual TTS-evaluation form). F0 and V/UV use the same frames.
Self-tests in tests/test_metrics.py: MCD(x, x) = 0, small for x + light noise, plausible
(roughly 4-10 dB) between two different recordings.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

SR = 16000
FRAME_PERIOD_MS = 5.0
MCEP_ORDER = 24
ALPHA = 0.42
F0_FLOOR, F0_CEIL = 60.0, 400.0   # male speakers
SPEECH_RANGE_DB = 40.0
_MCD_CONST = 10.0 / np.log(10.0) * np.sqrt(2.0)


@dataclass
class WorldFeatures:
    f0: np.ndarray        # [T] Hz, 0 = unvoiced
    mcep: np.ndarray      # [T, ORDER+1]
    speech: np.ndarray    # [T] bool, frame energy within SPEECH_RANGE_DB of the max
    duration_s: float


def _inverse_warp(w_tilde: np.ndarray, alpha: float) -> np.ndarray:
    """Map warped frequencies back to linear frequencies (all-pass warp with -alpha)."""
    a = -alpha
    return w_tilde + 2.0 * np.arctan(a * np.sin(w_tilde) / (1.0 - a * np.cos(w_tilde)))


def freqt(c1: np.ndarray, order: int, alpha: float) -> np.ndarray:
    """SPTK ``freqt`` (frequency transformation of cepstrum by the all-pass recursion), vectorised over frames.

    c1: [T, M1+1] cepstra -> [T, order+1] mel-cepstra. Port of SPTK freqt.c / pysptk.freqt.
    """
    T, m1p1 = c1.shape
    b = 1.0 - alpha * alpha
    c2 = np.zeros((T, order + 1))
    d = np.zeros((T, order + 1))
    for i in range(m1p1 - 1, -1, -1):
        d[:, 0] = c2[:, 0]
        c2[:, 0] = c1[:, i] + alpha * c2[:, 0]
        if order >= 1:
            d[:, 1] = c2[:, 1]
            c2[:, 1] = b * d[:, 0] + alpha * c2[:, 1]
        for j in range(2, order + 1):
            d[:, j] = c2[:, j]
            c2[:, j] = d[:, j - 1] + alpha * (c2[:, j] - c2[:, j - 1])
    return c2


def sp_to_mcep(sp: np.ndarray, order: int = MCEP_ORDER, alpha: float = ALPHA) -> np.ndarray:
    """WORLD power spectral envelope [T, N/2+1] -> mel-cepstrum [T, order+1] (== pysptk.sp2mc)."""
    logp = np.log(np.maximum(sp, 1e-12))
    c = np.fft.irfft(logp, axis=1)
    c[:, 0] /= 2.0
    half = c.shape[1] // 2
    c = c[:, : half + 1]
    c[:, half] /= 2.0
    return freqt(c, order, alpha)


def sp_to_mcep_interp(sp: np.ndarray, order: int = MCEP_ORDER, alpha: float = ALPHA) -> np.ndarray:
    """WORLD power spectral envelope [T, N/2+1] -> mel-cepstrum [T, order+1]."""
    n_bins = sp.shape[1]
    fft_size = 2 * (n_bins - 1)
    w = np.linspace(0.0, np.pi, n_bins)
    w_lin = _inverse_warp(w, alpha)                      # where to sample the linear spectrum
    log_amp = 0.5 * np.log(np.maximum(sp, 1e-12))         # log amplitude
    warped = np.stack([np.interp(w_lin, w, frame) for frame in log_amp])
    cep = np.fft.irfft(warped, n=fft_size, axis=1)[:, : order + 1]
    cep[:, 1:] *= 2.0
    return cep


def world_features(wav: np.ndarray, sr: int = SR) -> WorldFeatures:
    import pyworld as pw

    x = wav.astype(np.float64)
    f0, t = pw.harvest(x, sr, f0_floor=F0_FLOOR, f0_ceil=F0_CEIL, frame_period=FRAME_PERIOD_MS)
    sp = pw.cheaptrick(x, f0, t, sr)
    energy_db = 10.0 * np.log10(np.maximum(sp.mean(axis=1), 1e-20))
    speech = energy_db > energy_db.max() - SPEECH_RANGE_DB
    return WorldFeatures(f0=f0, mcep=sp_to_mcep(sp), speech=speech, duration_s=len(wav) / sr)


def dtw_path(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """DTW over mcep[:, 1:] (euclidean). Returns aligned index arrays (ia, ib) in time order."""
    import librosa

    _, wp = librosa.sequence.dtw(X=a[:, 1:].T, Y=b[:, 1:].T, metric="euclidean")
    wp = wp[::-1]
    return wp[:, 0], wp[:, 1]


def mcd_db(ref: np.ndarray, syn: np.ndarray, ia: np.ndarray, ib: np.ndarray) -> float:
    diff = ref[ia, 1:] - syn[ib, 1:]
    return float(np.mean(_MCD_CONST * np.sqrt(np.sum(diff**2, axis=1))))


def f0_metrics(f0_ref: np.ndarray, f0_syn: np.ndarray, ia: np.ndarray, ib: np.ndarray) -> dict:
    r, s = f0_ref[ia], f0_syn[ib]
    vr, vs = r > 0, s > 0
    both = vr & vs
    out = {"vuv_error": float(np.mean(vr != vs)), "n_voiced_both": int(both.sum())}
    if both.sum() >= 5:
        cents = 1200.0 * np.log2(s[both] / r[both])
        out["f0_rmse_cents"] = float(np.sqrt(np.mean(cents**2)))
        out["f0_corr"] = float(np.corrcoef(np.log(r[both]), np.log(s[both]))[0, 1]) if both.sum() > 2 else float("nan")
    else:
        out["f0_rmse_cents"] = float("nan")
        out["f0_corr"] = float("nan")
    return out


def speech_duration(wav: np.ndarray, top_db: float = 45.0) -> float:
    """Duration after trimming leading/trailing silence (same rule as data prep)."""
    import librosa

    _, (s, e) = librosa.effects.trim(wav, top_db=top_db, frame_length=1024, hop_length=256)
    return (e - s) / SR


def compare(ref_wav: np.ndarray, syn_wav: np.ndarray) -> dict:
    """All reference-based metrics for one (reference, synthesis) pair."""
    fr, fs = world_features(ref_wav), world_features(syn_wav)
    ia, ib = dtw_path(fr.mcep, fs.mcep)
    keep = fr.speech[ia]
    ia, ib = ia[keep], ib[keep]
    out = {"mcd_db": mcd_db(fr.mcep, fs.mcep, ia, ib), "n_frames": int(len(ia))}
    out.update(f0_metrics(fr.f0, fs.f0, ia, ib))
    d_ref, d_syn = speech_duration(ref_wav), speech_duration(syn_wav)
    out["dur_ref_s"], out["dur_syn_s"] = round(d_ref, 4), round(d_syn, 4)
    out["speaking_rate_ratio"] = float(d_ref / d_syn) if d_syn > 0 else float("nan")  # >1 = synthesis faster
    return out
