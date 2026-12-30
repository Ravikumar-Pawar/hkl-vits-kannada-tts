"""The web app's routes, with a stand-in for the model."""
import asyncio
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("fastapi")
from app.config.hkl_config import HKLConfig  # noqa: E402
from app.routers.api_routes.tts_routes import generate_tts, model_summary  # noqa: E402
from fastapi import HTTPException  # noqa: E402


def request(synthesize=lambda text: np.zeros(1600, dtype=np.float32)):
    model = SimpleNamespace(config=SimpleNamespace(), parameters=lambda: iter([]))
    service = SimpleNamespace(config=HKLConfig(), model=model, device="cpu", synth=SimpleNamespace(settings=dict, tokenizer=None),
                              served="trained checkpoint: x", synthesize=synthesize)
    return SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(hkl_inference=service)))


def test_model_summary_names_the_served_model():
    assert asyncio.run(model_summary(request()))["model"]["served"] == "trained checkpoint: x"


def test_tts_returns_audio_and_rejects_unreadable_text():
    assert asyncio.run(generate_tts(request(), {"text": "ಮನೆ"})).media_type == "audio/wav"

    def nothing_to_read(text):
        raise ValueError
    for r, data in [(request(), {"text": " "}), (request(nothing_to_read), {"text": "?!"})]:
        with pytest.raises(HTTPException) as e:
            asyncio.run(generate_tts(r, data))
        assert e.value.status_code == 400
