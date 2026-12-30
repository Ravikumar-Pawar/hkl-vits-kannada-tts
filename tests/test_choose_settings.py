"""The rule that chooses the training settings from the trial runs, and the configs made from it."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import choose_settings  # noqa: E402


def write_runs(tmp_path, **last_cer):
    for name in ("S1_audio", "S2_audio", "S1_voice", "S2_voice"):
        d = tmp_path / f"trial_{name}"
        d.mkdir()
        c = last_cer.get(name, 0.08)
        (d / "val_log.csv").write_text(f"val_cer,step\n0.07,0\n0.30,200\n{c},400\n{c},600\n", encoding="utf-8")


@pytest.mark.parametrize("cer, expected", [
    ({}, "audio"),
    ({"S2_audio": 0.15}, "voice"),                       # S1 and S2 must both pass
    ({"S1_audio": 0.15, "S2_voice": 0.15}, None),
])
def test_choice(tmp_path, cer, expected):
    write_runs(tmp_path, **cer)
    assert choose_settings.choose(tmp_path) == expected


def test_incomplete_trial_is_an_error(tmp_path):
    write_runs(tmp_path)
    (tmp_path / "trial_S2_audio" / "val_log.csv").write_text("val_cer,step\n0.07,0\n0.08,200\n", encoding="utf-8")
    with pytest.raises(ValueError):
        choose_settings.choose(tmp_path)


@pytest.mark.parametrize("setting", ["audio", "voice"])
def test_full_configs_use_exactly_the_trial_settings(tmp_path, setting):
    configs = REPO / "src/research/configs"
    subprocess.run([sys.executable, str(configs / "make_configs.py"), "--date", "20990101", "--protect", setting,
                    "--out_dir", str(tmp_path)], check=True, capture_output=True)
    schedule = {"max_steps", "eval_steps", "save_steps", "save_total_limit", "run_id", "output_dir"}
    for system in ("S1", "S2"):
        full = json.loads((tmp_path / f"{system}_s1_20990101_{setting}.json").read_text(encoding="utf-8"))
        trial = json.loads((configs / f"trial_{system}_{setting}.json").read_text(encoding="utf-8"))
        assert {k: v for k, v in full.items() if k not in schedule} == {k: v for k, v in trial.items() if k not in schedule}
        assert full["max_steps"] == 6000 and full["val_cer"]
