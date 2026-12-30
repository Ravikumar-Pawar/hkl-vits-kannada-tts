"""P1.7i: metric self-tests on real recordings (needs dataset/openslr79_16k from prepare_openslr79.py)."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
needs_audio = pytest.mark.skipif(not (REPO / "dataset" / "openslr79_16k" / "wavs").is_dir(), reason="prepared audio missing")

from research.eval import features as F  # noqa: E402
from research.eval.common import load_wav, read_table, text_for_scoring  # noqa: E402
from research.eval.stats import bootstrap_mean, holm, matched_runs  # noqa: E402


@pytest.fixture(scope="module")
def wavs():
    rows = read_table(REPO / "manifests" / "test.csv")
    by = {}
    for r in rows:
        by.setdefault(r["speaker"], []).append(r)
    spk = next(s for s, u in by.items() if len(u) >= 2)
    other = next(s for s in by if s != spk)
    return {"a": load_wav(REPO / by[spk][0]["wav_path"]), "a2": load_wav(REPO / by[spk][1]["wav_path"]),
            "b": load_wav(REPO / by[other][0]["wav_path"])}


@needs_audio
def test_identical_audio_scores_perfect(wavs):
    m = F.compare(wavs["a"], wavs["a"])
    assert m["mcd_db"] == 0.0 and m["f0_rmse_cents"] == 0.0 and m["vuv_error"] == 0.0
    assert m["speaking_rate_ratio"] == 1.0


@needs_audio
def test_mcd_grows_with_noise_and_stays_below_different_speech(wavs):
    rng = np.random.default_rng(0)
    a = wavs["a"]
    mcds = [F.compare(a, a + rng.normal(0, sd, a.shape).astype(np.float32))["mcd_db"] for sd in (0.0003, 0.003)]
    assert 0 < mcds[0] < mcds[1]
    assert mcds[0] < 3.5                                    # ~50 dB SNR: small
    different = F.compare(a, wavs["b"])["mcd_db"]
    assert different > mcds[0] and 4.0 < different < 16.0   # plausible range for different speech


@needs_audio
def test_mcep_matches_spectral_warping_cross_check(wavs):
    import pyworld as pw

    x = wavs["a"].astype(np.float64)
    f0, t = pw.harvest(x, 16000, f0_floor=60, f0_ceil=400, frame_period=5.0)
    sp = pw.cheaptrick(x, f0, t, 16000)
    a, b = F.sp_to_mcep(sp), F.sp_to_mcep_interp(sp)
    assert np.abs(a[:, 1:] - b[:, 1:]).max() < 0.02


@needs_audio
def test_speaking_rate_ratio_tracks_duration(wavs):
    from scipy.signal import resample

    a = wavs["a"]
    slow = resample(a, int(len(a) * 1.25)).astype(np.float32)   # 25% longer (pitch also drops; only rate is tested)
    m = F.compare(a, slow)
    assert 1.2 < 1 / m["speaking_rate_ratio"] < 1.3


def test_scoring_text_normalisation():
    assert text_for_scoring("ಕನ್ನಡ, ನಾಡು. ‘ಹೌದು’ ‌abc 12") == "ಕನ್ನಡ ನಾಡು ಹೌದು"


def test_stats_helpers():
    rng = np.random.default_rng(0)
    lo, hi = bootstrap_mean(np.arange(100, dtype=float), rng)
    assert lo < 49.5 < hi
    adj = holm([0.01, 0.04, 0.03])
    assert adj == pytest.approx([0.03, 0.06, 0.06])
    assert math.isnan(bootstrap_mean(np.array([1.0]), rng)[0])


def test_comparisons_use_the_same_training_seeds():
    s2 = [("S2_s1", 1), ("S2_s2", 2), ("S2_s3", 3)]
    assert matched_runs(s2, [("A1_s1", 1)]) == (["S2_s1"], ["A1_s1"])
    assert matched_runs(s2, [("S1_s1", 1), ("S1_s2", 2)]) == (["S2_s1", "S2_s2"], ["S1_s1", "S1_s2"])
    assert matched_runs(s2, [("S0n", 0)]) == (["S2_s1", "S2_s2", "S2_s3"], ["S0n"])     # S0n is not trained


def test_cmos_interval_counts_listeners_not_ratings():
    from research.mos.analyze_mos import clustered_bootstrap

    # 4 listeners who each always give the same score: 60 ratings, but only 4 independent opinions
    ratings = [(f"L{i}", f"s{k}", float(score)) for i, score in enumerate((-1, 0, 1, 2)) for k in range(15)]
    lo, hi = clustered_bootstrap(ratings, np.random.default_rng(0))
    values = np.array([r[2] for r in ratings])
    assert hi - lo > 2 * 2 * 1.96 * values.std() / np.sqrt(len(values)) and lo < values.mean() < hi
