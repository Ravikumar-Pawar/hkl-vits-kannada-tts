"""P1.2a: prepare OpenSLR-79 kn_in_male for training and evaluation.

Reads every WAV straight from ``dataset/raw/kn_in_male.zip`` (after verifying the
SHA-256 of the zip and of the index TSV), then for each utterance:

1. converts to mono float32,
2. resamples 48 kHz -> 16 kHz (soxr, very-high quality),
3. trims leading/trailing silence (librosa.effects.trim, top_db=TRIM_TOP_DB, with a
   small margin kept on both sides),
4. normalises loudness to TARGET_RMS_DBFS (RMS), lowering the gain if the peak would
   exceed PEAK_LIMIT,
5. writes ``dataset/openslr79_16k/wavs/<id>.wav`` (16-bit PCM, 16 kHz, mono).

A ``metadata.csv`` with raw and processed durations, trim points and the applied gain
is written next to the wavs, together with ``prepare_log.json`` recording every
parameter, so the step is reproducible and auditable.

Usage:
    python src/research/data/prepare_openslr79.py [--out dataset/openslr79_16k] [--workers 4]
"""
from __future__ import annotations

import argparse
import io
import json
import math
import sys
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from research.data.common import (  # noqa: E402
    EXPECTED_SPEAKERS,
    PREPARED_DIR,
    RAW_TSV,
    REPO_ROOT,
    RAW_ZIP,
    TARGET_SR,
    read_raw_tsv,
    require_openslr79,
    speaker_id_from_utt_id,
    verify_raw_files,
    write_csv,
)

TRIM_TOP_DB = 45.0          # frames more than 45 dB below the peak count as silence
TRIM_MARGIN_S = 0.05        # keep 50 ms before/after the detected speech
TARGET_RMS_DBFS = -20.0     # loudness target after trimming
PEAK_LIMIT = 0.99           # never exceed this absolute sample value
MIN_KEEP_S = 0.5            # refuse to write anything shorter than this (would indicate a trim bug)
SOXR_QUALITY = "VHQ"


def condition_audio(source) -> tuple[np.ndarray, dict]:
    """Read ``source`` (path or file object) -> (16 kHz mono trimmed, levelled float32 audio, metadata).

    Shared by every dataset, so all corpora get exactly the same audio treatment.
    """
    import librosa
    import soundfile as sf
    import soxr

    audio, sr = sf.read(source, dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)
    raw_duration = len(audio) / sr
    if sr != TARGET_SR:
        audio = soxr.resample(audio, sr, TARGET_SR, quality=SOXR_QUALITY)

    # Trim silence with a margin.
    _, (start, end) = librosa.effects.trim(audio, top_db=TRIM_TOP_DB, frame_length=1024, hop_length=256)
    margin = int(TRIM_MARGIN_S * TARGET_SR)
    start = max(0, start - margin)
    end = min(len(audio), end + margin)
    trimmed = audio[start:end]
    if len(trimmed) / TARGET_SR < MIN_KEEP_S:
        # Fall back to the untrimmed signal rather than produce an unusable clip.
        trimmed, start, end = audio, 0, len(audio)
        trim_fallback = True
    else:
        trim_fallback = False

    # RMS loudness normalisation with a peak guard.
    rms = float(np.sqrt(np.mean(trimmed**2)) + 1e-12)
    gain = 10 ** (TARGET_RMS_DBFS / 20) / rms
    peak = float(np.max(np.abs(trimmed)) + 1e-12)
    if peak * gain > PEAK_LIMIT:
        gain = PEAK_LIMIT / peak
    out = np.clip(trimmed * gain, -1.0, 1.0).astype(np.float32)

    return out, {
        "source_sr": sr,
        "duration_raw_s": round(raw_duration, 4),
        "duration_s": round(len(out) / TARGET_SR, 4),
        "trim_start_s": round(start / TARGET_SR, 4),
        "trim_end_s": round(end / TARGET_SR, 4),
        "trim_fallback": int(trim_fallback),
        "gain_db": round(20 * math.log10(gain), 3),
        "peak_out": round(float(np.max(np.abs(out))), 4),
    }


def _process_one(args: tuple[str, str, bytes, str]) -> dict:
    """Worker: (utt_id, text, wav_bytes, out_path) -> metadata row."""
    import soundfile as sf

    utt_id, text, wav_bytes, out_path = args
    out, info = condition_audio(io.BytesIO(wav_bytes))
    sf.write(out_path, out, TARGET_SR, subtype="PCM_16")
    return {"id": utt_id, "speaker": speaker_id_from_utt_id(utt_id), "text": text, "wav_path": out_path, **info}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--zip", type=Path, default=RAW_ZIP)
    ap.add_argument("--tsv", type=Path, default=RAW_TSV)
    ap.add_argument("--out", type=Path, default=PREPARED_DIR)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None, help="process only the first N utterances (smoke test)")
    args = ap.parse_args()
    require_openslr79("prepare_openslr79.py")

    t0 = time.time()
    print("Verifying raw file hashes ...")
    verify_raw_files(args.zip, args.tsv)
    rows = read_raw_tsv(args.tsv)
    if args.limit:
        rows = rows[: args.limit]

    wav_dir = args.out / "wavs"
    wav_dir.mkdir(parents=True, exist_ok=True)

    print(f"Reading {len(rows)} wavs from {args.zip.name} and writing 16 kHz copies to {wav_dir} ...")
    with zipfile.ZipFile(args.zip) as zf:
        members = {Path(n).stem: n for n in zf.namelist() if n.endswith(".wav")}
        missing = [u for u, _ in rows if u not in members]
        if missing:
            raise RuntimeError(f"{len(missing)} ids from the TSV have no wav in the zip, e.g. {missing[:5]}")
        jobs = [
            (utt_id, text, zf.read(members[utt_id]), str(wav_dir / f"{utt_id}.wav"))
            for utt_id, text in rows
        ]

    results: list[dict] = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for i, row in enumerate(ex.map(_process_one, jobs, chunksize=16), 1):
            # store wav paths relative to the repo root so manifests are portable
            row["wav_path"] = Path(row["wav_path"]).resolve().relative_to(REPO_ROOT).as_posix()
            results.append(row)
            if i % 250 == 0 or i == len(jobs):
                print(f"  {i}/{len(jobs)}")

    fieldnames = list(results[0].keys())
    write_csv(args.out / "metadata.csv", results, fieldnames)

    speakers = sorted({r["speaker"] for r in results})
    durations = np.array([r["duration_s"] for r in results])
    raw_durations = np.array([r["duration_raw_s"] for r in results])
    log = {
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "zip": str(args.zip),
        "tsv": str(args.tsv),
        "n_utterances": len(results),
        "n_speakers": len(speakers),
        "target_sr": TARGET_SR,
        "soxr_quality": SOXR_QUALITY,
        "trim_top_db": TRIM_TOP_DB,
        "trim_margin_s": TRIM_MARGIN_S,
        "target_rms_dbfs": TARGET_RMS_DBFS,
        "peak_limit": PEAK_LIMIT,
        "n_trim_fallback": int(sum(r["trim_fallback"] for r in results)),
        "hours_raw": round(float(raw_durations.sum() / 3600), 4),
        "hours_after_trim": round(float(durations.sum() / 3600), 4),
        "mean_trimmed_s": round(float((raw_durations - durations).mean()), 4),
        "elapsed_s": round(time.time() - t0, 1),
    }
    (args.out / "prepare_log.json").write_text(json.dumps(log, indent=2), encoding="utf-8")
    print(json.dumps(log, indent=2))
    if not args.limit and len(speakers) != EXPECTED_SPEAKERS:
        raise RuntimeError(f"Expected {EXPECTED_SPEAKERS} speakers, found {len(speakers)}")


if __name__ == "__main__":
    main()
