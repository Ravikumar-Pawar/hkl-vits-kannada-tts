"""build_dataset.py / convert_corpus.py on small made-up corpora (no downloads needed)."""
from __future__ import annotations

import csv
import json
import random

import numpy as np
import pytest

pytest.importorskip("librosa")
sf = pytest.importorskip("soundfile")

from research.data import build_dataset as B  # noqa: E402
from research.data.common import REPO_ROOT, dataset_paths, read_csv  # noqa: E402
from research.data.convert_corpus import convert  # noqa: E402

WORDS = "ಮನೆ ಮರ ನೀರು ಹಾಲು ಊಟ ಶಾಲೆ ಪುಸ್ತಕ ನದಿ ಬೆಟ್ಟ ಹೂವು ಹಣ್ಣು ಕನ್ನಡ ನಾಡು ರಾಜ್ಯ ಜನರು ಕೆಲಸ".split()


def sentence(i: int) -> str:
    return f"{WORDS[i % 16]} {WORDS[(i // 16) % 16]} {WORDS[(i // 256) % 16]} ಇದೆ."


def write_wav(path, seconds=1.0, sr=22050, amp=0.3, channels=1):
    path.parent.mkdir(parents=True, exist_ok=True)
    t = np.arange(int(seconds * sr)) / sr
    x = amp * np.sin(2 * np.pi * 150 * t)
    sf.write(path, np.stack([x] * channels, axis=1), sr)


def write_table(path, rows, fields=("speaker", "wav_path", "text"), delimiter=","):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, delimiter=delimiter)
        w.writeheader(); w.writerows(rows)
    return path


def corpus(folder, n_per_speaker=20, speakers=("ravi", "asha"), same_sentences=False):
    rows = []
    for s_i, s in enumerate(speakers):
        for i in range(n_per_speaker):
            write_wav(folder / s / f"{i:03d}.wav", seconds=0.8)
            rows.append({"speaker": s, "wav_path": f"{s}/{i:03d}.wav", "text": sentence(i if same_sentences else s_i * 100 + i)})
    return rows


def manifests(paths):
    return {s: read_csv(paths.manifests / f"{s}.csv") for s in ("train", "val", "test")}


def item(i, speaker="a", key=None, split="", text="ಮನೆ"):
    return {"utt_id": f"{speaker}{i:05d}", "speaker": speaker, "key": key or f"k{speaker}{i}", "split": split, "text": text}


# ---------------------------------------------------------------------------- whole build
def test_build_end_to_end_with_export(tmp_path):
    src = tmp_path / "src"
    rows = corpus(src)
    write_wav(src / "stereo48k.wav", sr=48000, channels=2)
    rows.append({"speaker": "ravi", "wav_path": "stereo48k.wav", "text": "ಬೆಲೆ 250 ಆಗಿದೆ"})
    table = write_table(src / "metadata.csv", rows)
    paths = B.build(table, "mini", root=tmp_path, workers=1)
    m = manifests(paths)
    assert {k: len(v) for k, v in m.items()} == {"train": 35, "val": 2, "test": 4}
    assert {r["speaker"] for r in m["test"]} == {"ravi", "asha"}
    assert len({r["id"] for v in m.values() for r in v}) == 41            # 000.wav exists for both speakers
    assert next(r for r in m["train"] if r["id"] == "stereo48k")["special"] == "1"
    for r in m["train"] + m["test"]:
        info = sf.info(tmp_path / r["wav_path"])
        assert (info.samplerate, info.channels, info.subtype) == (16000, 1, "PCM_16")

    from datasets import Audio, load_from_disk

    ds = load_from_disk(str(paths.hf))["train"].cast_column("audio", Audio(decode=False))
    assert {(r["speaker"], r["speaker_id"]) for r in ds} == {("asha", 0), ("ravi", 1)}
    assert ds[0]["audio"]["bytes"]                                        # audio travels with the folder

    # same table again: identical manifests; changed table: refused, unless asked for
    before = (paths.manifests / "SHA256SUMS").read_bytes()
    B.build(table, "mini", root=tmp_path, workers=1, export=False)
    assert (paths.manifests / "SHA256SUMS").read_bytes() == before
    assert b"\r" not in before
    write_table(table, rows[:-1])
    with pytest.raises(SystemExit, match="already built"):
        B.build(table, "mini", root=tmp_path, workers=1, export=False)
    B.build(table, "mini", root=tmp_path, workers=1, export=False, allow_resplit=True)


def test_changed_options_cannot_move_a_frozen_split(tmp_path):
    table = write_table(tmp_path / "src" / "t.csv", corpus(tmp_path / "src"))
    B.build(table, "mini", root=tmp_path, workers=1, export=False)
    with pytest.raises(SystemExit, match="frozen"):
        B.build(table, "mini", root=tmp_path, workers=1, export=False, test_frac=0.3)


def test_bad_rows_are_reported_with_reasons(tmp_path):
    src = tmp_path / "src"
    rows = corpus(src, 30, ("ravi",))
    write_wav(src / "short.wav", 0.2); write_wav(src / "long.wav", 21); write_wav(src / "silent.wav", amp=0.0)
    write_wav(src / "ok.wav"); write_wav(src / "ok2.wav")
    (src / "broken.wav").write_bytes(b"not audio")
    bad = {"short.wav": "shorter", "long.wav": "longer", "silent.wav": "silent", "broken.wav": "unreadable", "gone.wav": "not found"}
    rows += [{"speaker": "ravi", "wav_path": w, "text": sentence(500 + i)} for i, w in enumerate(bad)]
    rows += [{"speaker": "ravi", "wav_path": "ok.wav", "text": "WhatsApp ಬಂದಿದೆ"}, {"speaker": "", "wav_path": "ok.wav", "text": "ಮನೆ"},
             {"speaker": "ravi", "wav_path": "ok.wav", "text": "ಮನೆ " * 100}, {"speaker": "ravi", "wav_path": "ok2.wav", "text": ""},
             {"speaker": "ravi", "wav_path": "ravi/000.wav", "text": sentence(900)}]
    table = write_table(src / "t.csv", rows)
    with pytest.raises(SystemExit, match="unusable"):
        B.build(table, "mini", root=tmp_path, workers=1, export=False)
    paths = B.build(table, "mini", root=tmp_path, workers=1, export=False, max_skip_frac=0.5)
    skipped = read_csv(paths.prepared / "skipped.csv")
    reasons = {r["wav_path"]: r["reason"] for r in skipped}
    assert len(skipped) == 10
    for wav, word in bad.items():
        assert word in reasons[wav], (wav, reasons[wav])
    assert sum(len(v) for v in manifests(paths).values()) == 30


def test_table_formats(tmp_path):
    text = 'ಅವರು "ಹೌದು", ಎಂದರು'
    for delim, header in ((",", ("author", "wave_path", "text")), ("\t", ("Speaker", "path", "transcript"))):
        p = tmp_path / f"t{ord(delim)}.csv"
        if delim == ",":
            write_table(p, [dict(zip(header, ("a", "x.wav", text)))], header)
        else:
            p.write_text("\ufeff" + delim.join(header) + "\n" + delim.join(("a", "x.wav", text)) + "\n", encoding="utf-8")
        rows, cols = B.read_input_table(p)
        assert cols == {"speaker", "wav_path", "text"} and rows[0]["text"] == text
    (tmp_path / "bad.csv").write_text("speaker,wav_path,text\na,x.wav,ಮನೆ, ಮರ\n", encoding="utf-8")
    rows, _ = B.read_input_table(tmp_path / "bad.csv")
    assert "too many columns" in B.check_rows(rows, tmp_path, None)[1][0]["reason"]   # not silently cut at the comma
    (tmp_path / "nohead.csv").write_text("a,x.wav,ಮನೆ\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="header"):
        B.read_input_table(tmp_path / "nohead.csv")


def test_ids_are_unique_safe_and_order_independent():
    rows = [{"speaker": s, "wav_path": p} for s, p in (("a", "x/1.wav"), ("b", "y/1.wav"), ("a", "z/1.wav"), ("a", "ಮನೆ.wav"), ("a", "../../A b.wav"))]
    again = [dict(r) for r in reversed(rows)]
    B.make_ids(rows); B.make_ids(again)
    ids = [r["utt_id"] for r in rows]
    assert len({i.lower() for i in ids}) == 5 and all(i.isascii() and "/" not in i and " " not in i for i in ids)
    assert ids == [r["utt_id"] for r in reversed(again)]


# ---------------------------------------------------------------------------- split rules
def check_no_shared_sentences(rows, assign):
    where = {}
    for r in rows:
        if r["utt_id"] in assign:
            where.setdefault(r["key"], set()).add(assign[r["utt_id"]])
    assert all(len(s) == 1 for s in where.values())


def test_split_sizes_caps_and_determinism():
    rows = [item(i) for i in range(20000)]
    assign, left, _ = B.assign_splits(rows)
    n = {s: sum(v == s for v in assign.values()) for s in B.SPLITS}
    assert (n["test"], n["val"], left) == (500, 200, [])
    shuffled = rows[:]; random.Random(0).shuffle(shuffled)
    assert B.assign_splits(shuffled)[0] == assign


def test_split_when_every_sentence_is_read_by_two_speakers():
    rows = [item(i, s, key=f"k{i}") for s in "ab" for i in range(100)]
    assign, _, _ = B.assign_splits(rows)
    check_no_shared_sentences(rows, assign)
    assert sum(v == "test" for v in assign.values()) == 20 and sum(v == "val" for v in assign.values()) == 10


def test_small_speakers_and_special_transcripts_stay_in_train():
    rows = [item(i) for i in range(50)] + [item(i, "tiny") for i in range(9)] + [item(100 + i, text="ಬೆಲೆ 20") for i in range(50)]
    assign, _, _ = B.assign_splits(rows)
    held = [r for r in rows if assign[r["utt_id"]] != "train"]
    assert held and all(r["speaker"] == "a" and r["text"] == "ಮನೆ" for r in held)


def test_split_named_by_the_table_is_kept_exactly():
    rows = [item(i) for i in range(100)] + [item(200 + i, split="test") for i in range(5)] + [item(300, key="ka200", split="test")]
    rows.append(item(301, key="ka201"))      # same sentence as a test row: must not be trained on
    rows[-1]["key"] = rows[101]["key"]
    assign, left, notes = B.assign_splits(rows)
    assert {u for u, s in assign.items() if s == "test"} == {r["utt_id"] for r in rows if r["split"] == "test"}
    assert left == ["a00301"] and notes["given_by_table"] == ["test"]
    assert sum(v == "val" for v in assign.values()) == 5
    check_no_shared_sentences(rows, assign)


def test_eval_speaker_without_training_clips_is_refused(tmp_path):
    rows = corpus(tmp_path / "src")
    for r in rows:
        r["split"] = "test" if r["speaker"] == "asha" else ""
    table = write_table(tmp_path / "src" / "t.csv", rows, ("speaker", "wav_path", "text", "split"))
    with pytest.raises(SystemExit, match="asha"):
        B.build(table, "mini", root=tmp_path, workers=1, export=False)


# ---------------------------------------------------------------------------- converters
def test_convert_syspin_then_build(tmp_path):
    spk = tmp_path / "SYSPIN" / "Kannada_Male"
    transcripts = {}
    for i in range(24):
        domain = "EVAL" if i < 3 else "FOOD"
        utt = f"IISc_SYSPINProject_kn_m_{domain}_{i:05d}"
        write_wav(spk / "wavs" / f"{utt}.wav", sr=48000)
        transcripts[utt] = {"Transcript": sentence(i), "Domain": domain}
    (spk / "IISc_SYSPINProject_kn_m_Spk0001_HC_Transcripts.json").write_text(
        json.dumps({"MetaData": {}, "SpeakersMetaData": {}, "Transcripts": transcripts}, ensure_ascii=False), encoding="utf-8")
    table = convert("syspin", tmp_path / "SYSPIN")
    paths = B.build(table, "syspin_kn_m", root=tmp_path, workers=1, export=False)
    m = manifests(paths)
    assert [r["id"] for r in m["test"]] == [f"IISc_SYSPINProject_kn_m_EVAL_{i:05d}" for i in range(3)]
    assert {r["speaker"] for v in m.values() for r in v} == {"kn_m_Spk0001"} and len(m["val"]) == 1


def test_convert_other_layouts(tmp_path):
    a = tmp_path / "openslr"
    for i in ("knf_00883_01", "knf_00884_01"):
        write_wav(a / "wavs" / f"{i}.wav")
    (a / "line_index.tsv").write_text("knf_00883_01\tಮನೆ\nknf_00884_01\tಮರ\nknf_1_99\tನದಿ\n", encoding="utf-8")
    rows = read_csv(convert("openslr", a))
    assert [r["speaker"] for r in rows] == ["knf_00883", "knf_00884", "knf_1"]
    assert rows[0]["wav_path"] == "wavs/knf_00883_01.wav" and rows[2]["wav_path"] == "knf_1_99.wav"

    b = tmp_path / "lj"
    write_wav(b / "wavs" / "LJ1.wav")
    (b / "metadata.csv").write_text('LJ1|ಅವರು "ಹೌದು|x\n', encoding="utf-8")
    assert read_csv(convert("ljspeech", b, speaker="me"))[0]["text"] == 'ಅವರು "ಹೌದು'
    with pytest.raises(SystemExit, match="speaker"):
        convert("ljspeech", b)

    c = tmp_path / "slr126"
    for part in ("train", "test"):               # the same file name in both parts must pair up correctly
        write_wav(c / part / "audio_files" / "S01_1.wav")
        (c / part / "trans_files").mkdir()
        (c / part / "trans_files" / "S01_1.txt").write_text("ಮನೆ" if part == "train" else "ಮರ", encoding="utf-8")
    rows = read_csv(convert("paired", c, speaker_regex=r"(S\d+)_", folder_split=True))
    assert {(r["split"], r["text"], r["speaker"]) for r in rows} == {("train", "ಮನೆ", "S01"), ("test", "ಮರ", "S01")}


# ---------------------------------------------------------------------------- paths and speaker names
def test_default_dataset_keeps_its_original_paths():
    p = dataset_paths()
    assert (p.manifests, p.hf, p.outputs) == (REPO_ROOT / "manifests", REPO_ROOT / "dataset" / "hf_openslr79", REPO_ROOT / "outputs")
    q = dataset_paths("other")
    assert not {q.manifests, q.hf, q.outputs, q.results, q.prepared} & {p.manifests, p.hf, p.outputs, p.results, p.prepared}
    for bad in ("../x", "A B", ""):
        if bad:
            with pytest.raises(ValueError):
                dataset_paths(bad)
    with pytest.raises(SystemExit):
        B.build("x.csv", "openslr79")


def test_synthesizer_maps_speaker_names_and_rejects_unknown_ones():
    pytest.importorskip("torch")
    from types import SimpleNamespace

    from research.hkl.synthesize import Synthesizer

    s = Synthesizer.__new__(Synthesizer)
    s.kind, s.model = "hkl", SimpleNamespace(config=SimpleNamespace(num_speakers=2))
    s.speaker_map = {"00180": 0, "00271": 1}
    assert (s.speaker_index("00271"), s.speaker_index("271"), s.speaker_index(None)) == (1, 1, 0)
    with pytest.raises(ValueError, match="unknown speaker"):
        s.speaker_index("99999")
