"""The model/ folder of the web app holds exactly one model; a new one replaces it."""
import importlib.util
import json
import sys
import zipfile
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file

REPO = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("use_model", REPO / "scripts" / "use_model.py")
use_model = importlib.util.module_from_spec(spec)
spec.loader.exec_module(use_model)


def make_run(folder: Path, value: float, hkl: bool, finished: str) -> Path:
    (folder / "best").mkdir(parents=True)
    save_file({"w": torch.tensor([value]), "discriminator.w": torch.zeros(3)}, folder / "best" / "model.safetensors")
    (folder / "best" / "config.json").write_text(json.dumps({"hkl_enabled": hkl}))
    for f in use_model.NEEDED:
        (folder / f).write_text(json.dumps({"finished": finished}))
    (folder / "train.log").write_text("log")
    return folder


def files(folder: Path) -> set[str]:
    return {p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file()}


def test_new_model_replaces_the_old_one(tmp_path, monkeypatch):
    model = tmp_path / "model"
    monkeypatch.setattr(use_model, "MODEL_DIR", model)
    use_model.install(make_run(tmp_path / "old", 1.0, True, "2026-01-01"), model)
    (model / "config" / "left_over.json").write_text("{}")
    use_model.install(make_run(tmp_path / "new", 2.0, True, "2026-02-01"), model)
    assert files(model) == {"model.safetensors", "config/config.json"} | {f"config/{f}" for f in use_model.NEEDED}
    weights = load_file(model / "model.safetensors")
    assert set(weights) == {"w"} and weights["w"].item() == 2.0


def test_incomplete_run_keeps_the_old_model(tmp_path):
    model = tmp_path / "model"
    use_model.install(make_run(tmp_path / "old", 1.0, True, "2026-01-01"), model)
    bad = make_run(tmp_path / "bad", 2.0, True, "2026-02-01")
    (bad / "vocab.json").unlink()
    before = files(model)
    with pytest.raises(SystemExit, match="vocab.json"):
        use_model.install(bad, model)
    assert files(model) == before and load_file(model / "model.safetensors")["w"].item() == 1.0


@pytest.mark.parametrize("extra,value", [([], 2.0), (["--run", "S1_a"], 1.0)])
def test_zip_from_kaggle_uses_the_hkl_model_unless_named(tmp_path, monkeypatch, extra, value):
    make_run(tmp_path / "z" / "model" / "S1_a", 1.0, False, "2026-03-01")
    make_run(tmp_path / "z" / "model" / "S2_a", 2.0, True, "2026-02-01")
    with zipfile.ZipFile(tmp_path / "r.zip", "w") as z:
        for f in files(tmp_path / "z"):
            z.write(tmp_path / "z" / f, f)
    installed = tmp_path / "model"
    real = use_model.install
    monkeypatch.setattr(use_model, "install", lambda run: real(run, installed))
    monkeypatch.setattr(sys, "argv", ["use_model.py", str(tmp_path / "r.zip"), *extra])
    use_model.main()
    assert load_file(installed / "model.safetensors")["w"].item() == value
