"""Convert a downloaded (and unpacked) corpus into the table that build_dataset.py reads.

    python src/research/data/convert_corpus.py syspin   <folder>    # *_Transcripts.json + wavs/ ; EVAL domain -> test
    python src/research/data/convert_corpus.py openslr  <folder>    # index .tsv (id, text) or (id, speaker, text) + wavs
    python src/research/data/convert_corpus.py ljspeech <folder>    # metadata.csv (id|text|...) + wavs/
    python src/research/data/convert_corpus.py paired   <folder>    # one .txt per audio file, same file name

Writes <folder>/hkl_input.csv (or --out). Audio is not touched. For any other corpus, write a table with
the columns speaker, wav_path, text yourself; no code is needed.

Speakers: syspin takes them from the JSON file name, openslr from the index or the clip id
(knm_00180_0001 -> knm_00180). Otherwise use one of
    --speaker NAME            everything is one speaker
    --speaker_regex REGEX     first group, searched in the path below <folder>, e.g. "(spk\\d+)_"
    --speaker_from_folder     name of the folder that holds the audio file
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from research.data.common import write_csv  # noqa: E402

AUDIO_EXT = {".wav", ".flac", ".ogg", ".mp3"}
OUT_NAME = "hkl_input.csv"


def audio_index(folder: Path) -> dict[str, list[Path]]:
    index: dict[str, list[Path]] = {}
    for p in sorted(folder.rglob("*")):
        if p.suffix.lower() in AUDIO_EXT:
            index.setdefault(p.stem, []).append(p)
    if not index:
        raise SystemExit(f"no audio files under {folder} (unpack the archives first)")
    return index


def find_audio(index: dict[str, list[Path]], stem: str, near: Path) -> Path | None:
    """The clip called ``stem``; if several folders have one, the clip closest to ``near``."""
    hits = index.get(stem, [])
    if len(hits) <= 1:
        return hits[0] if hits else None
    shared = [len(os.path.commonpath([p.parent, near])) for p in hits]
    if shared.count(max(shared)) > 1:
        raise SystemExit(f"several audio files are called {stem!r}, e.g. {hits[0]} and {hits[1]}; convert the folders separately")
    return hits[shared.index(max(shared))]


def syspin(folder: Path, speaker_of) -> list[dict]:
    files = sorted(folder.rglob("*_Transcripts.json"))
    if not files:
        raise SystemExit(f"no *_Transcripts.json under {folder}")
    index, rows = audio_index(folder), []
    for f in files:
        # IISc_SYSPINProject_kn_m_Spk0001_HC_Transcripts.json -> kn_m_Spk0001 (HC and NHC are the same voice)
        name = re.sub(r"^IISc_SYSPIN(Project)?_|_Transcripts$", "", f.stem)
        name = re.sub(r"_N?HC$", "", name)
        for utt, d in json.loads(f.read_text(encoding="utf-8-sig"))["Transcripts"].items():
            rows.append({"id": utt, "audio": find_audio(index, utt, f.parent), "text": d["Transcript"],
                         "speaker": speaker_of(f) or name,
                         "split": "test" if str(d.get("Domain", "")).strip().upper().startswith("EVAL") else ""})
    return rows


def openslr(folder: Path, speaker_of, index_file: Path | None = None) -> list[dict]:
    files = [index_file] if index_file else sorted(folder.rglob("*.tsv"))
    if not files:
        raise SystemExit(f"no .tsv index under {folder} (use --index if it has another name)")
    index, rows = audio_index(folder), []
    for f in files:
        for n, line in enumerate(f.read_text(encoding="utf-8-sig").splitlines(), 1):
            if not line.strip():
                continue
            parts = [p.strip() for p in line.split("\t")]
            if len(parts) not in (2, 3):
                raise SystemExit(f"{f}, line {n}: expected 'id<TAB>text' or 'id<TAB>speaker<TAB>text', got {len(parts)} fields")
            utt = Path(parts[0]).stem if Path(parts[0]).suffix.lower() in AUDIO_EXT else parts[0]
            audio = find_audio(index, utt, f.parent)
            speaker = speaker_of(audio) or (parts[1] if len(parts) == 3 else utt.rpartition("_")[0])
            rows.append({"id": utt, "audio": audio, "text": parts[-1], "speaker": speaker})
    return rows


def ljspeech(folder: Path, speaker_of) -> list[dict]:
    index, rows = audio_index(folder), []
    with open(folder / "metadata.csv", encoding="utf-8-sig", newline="") as f:
        for parts in csv.reader(f, delimiter="|", quoting=csv.QUOTE_NONE):
            if len(parts) >= 2:
                utt = Path(parts[0]).stem if Path(parts[0]).suffix.lower() in AUDIO_EXT else parts[0].strip()
                audio = find_audio(index, utt, folder)
                rows.append({"id": utt, "audio": audio, "text": parts[1], "speaker": speaker_of(audio)})
    return rows


def paired(folder: Path, speaker_of, folder_split: bool = False) -> list[dict]:
    texts: dict[str, list[Path]] = {}
    for p in sorted(folder.rglob("*.txt")):
        texts.setdefault(p.stem, []).append(p)
    rows = []
    for stem, files in audio_index(folder).items():
        for audio in files:
            txt = find_audio(texts, stem, audio.parent)
            split = ""
            if folder_split:
                parts = {p.lower() for p in audio.relative_to(folder).parts[:-1]}
                split = next((s for s in ("test", "train") if s in parts), "")
            rows.append({"id": stem, "audio": audio, "text": txt.read_text(encoding="utf-8-sig") if txt else "",
                         "speaker": speaker_of(audio), "split": split})
    return rows


def convert(kind: str, folder: Path, out: Path | None = None, speaker: str | None = None, speaker_regex: str | None = None,
            speaker_from_folder: bool = False, index: Path | None = None, folder_split: bool = False) -> Path:
    folder = Path(folder).resolve()
    if not folder.is_dir():
        raise SystemExit(f"{folder} is not a folder (unpack the archive first)")
    out = (out or folder / OUT_NAME).resolve()

    def speaker_of(p: Path | None) -> str:
        if speaker:
            return speaker
        if p is None:
            return ""
        if speaker_regex:
            m = re.search(speaker_regex, p.relative_to(folder).as_posix())
            return (m.group(1) if m.groups() else m.group(0)) if m else ""
        return p.parent.name if speaker_from_folder else ""

    if kind == "syspin":
        rows = syspin(folder, speaker_of)
    elif kind == "openslr":
        rows = openslr(folder, speaker_of, index)
    elif kind == "ljspeech":
        rows = ljspeech(folder, speaker_of)
    elif kind == "paired":
        rows = paired(folder, speaker_of, folder_split)
    else:
        raise SystemExit(f"unknown corpus type {kind!r}")
    if not rows:
        raise SystemExit("no clips found")
    if not any(r["speaker"] for r in rows):
        raise SystemExit("No speaker names found. Pass --speaker NAME, --speaker_regex or --speaker_from_folder.")

    no_audio = sum(r["audio"] is None for r in rows)
    for r in rows:
        r["text"] = " ".join(r["text"].split())
        p = r.pop("audio")
        # a missing file keeps its expected name, so build_dataset.py lists it as "audio file not found"
        if p is None:
            r["wav_path"] = f"{r['id']}.wav"
        else:  # relative paths keep working when the whole folder is moved to another machine
            r["wav_path"] = (p.relative_to(out.parent) if p.is_relative_to(out.parent) else p).as_posix()
    write_csv(out, rows, ["speaker", "wav_path", "text", "id", "split"])
    speakers = Counter(r["speaker"] or "(none)" for r in rows)
    print(f"{len(rows)} clips, {len(speakers)} speaker(s): " + ", ".join(f"{s} ({n})" for s, n in speakers.most_common(8)))
    n_test = sum(r.get("split") == "test" for r in rows)
    if n_test:
        print(f"{n_test} clips are marked as test by the corpus")
    if no_audio:
        print(f"WARNING: {no_audio} transcripts have no audio file")
    print("written", out)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("kind", choices=["syspin", "openslr", "ljspeech", "paired"])
    ap.add_argument("folder", type=Path)
    ap.add_argument("--out", type=Path, default=None)
    who = ap.add_mutually_exclusive_group()
    who.add_argument("--speaker", default=None)
    who.add_argument("--speaker_regex", default=None)
    who.add_argument("--speaker_from_folder", action="store_true")
    ap.add_argument("--index", type=Path, default=None, help="openslr: the index file, if it is not a .tsv in the folder")
    ap.add_argument("--folder_split", action="store_true", help="paired: folders called test/train set the split")
    a = ap.parse_args()
    convert(a.kind, a.folder, a.out, a.speaker, a.speaker_regex, a.speaker_from_folder, a.index, a.folder_split)


if __name__ == "__main__":
    main()
