from io import BytesIO

import soundfile as sf
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse
router = APIRouter()


@router.post("/tts")
async def generate_tts(request: Request, data: dict):

    text = data.get("text")

    if not isinstance(text, str) or not text.strip():

        raise HTTPException(status_code=400, detail="Text required")

    hkl_inference = request.app.state.hkl_inference

    try:
        wav = hkl_inference.synthesize(text)
    except ValueError:  # nothing the model can read
        raise HTTPException(status_code=400, detail="The text has no Kannada letters or numbers to read")

    audio_buffer = BytesIO()

    sf.write(audio_buffer, wav, hkl_inference.config.sample_rate, format="WAV")

    audio_buffer.seek(0)

    return StreamingResponse(audio_buffer, media_type="audio/wav")


@router.get("/model-summary")
async def model_summary(request: Request):

    hkl_inference = request.app.state.hkl_inference

    config = hkl_inference.config

    model = hkl_inference.model


    summary = {
        # -----------------------
        # Runtime
        # -----------------------
        "status": "Loaded",
        "device": hkl_inference.device,
        # -----------------------
        # Model
        # -----------------------
        "model": {
            "class": model.__class__.__name__,
            "base_model": config.mms_model_name,
            "served": hkl_inference.served,
            "parameters": sum(p.numel() for p in model.parameters()),
            "trainable_parameters": sum(
                p.numel() for p in model.parameters() if p.requires_grad
            ),
        },
        # -----------------------
        # Kannada linguistic encoder (None when serving plain MMS / S1)
        # -----------------------
        "hkl": {
            "enabled": bool(getattr(model.config, "hkl_enabled", False)),
            "alpha": (float(model.text_encoder.hkl.alpha) if getattr(getattr(model, "text_encoder", None), "hkl", None) is not None else None),
            "settings": hkl_inference.synth.settings(),
        },
        # -----------------------
        # Audio
        # -----------------------
        "audio": {"sample_rate": config.sample_rate, "format": config.audio_format},
        # -----------------------
        # Tokenizer
        # -----------------------
        "tokenizer": {
            "class": hkl_inference.synth.tokenizer.__class__.__name__,
            "model": config.mms_model_name,
        },
        # -----------------------
        # Normalization
        # -----------------------
        "text_normalization": {
            "enabled": config.normalize_text,
            "numbers": config.expand_numbers,
            "symbols": config.expand_symbols,
            "punctuation": config.preserve_punctuation,
        },
        # -----------------------
        # Architecture
        # -----------------------
        "pipeline": [
            "Kannada Text Normalizer",
            "MMS Kannada Tokenizer",
            "Kannada G2P (phones for the Kannada linguistic encoder)",
            "MMS-VITS text encoder (+ HKL adapter when a trained HKL checkpoint is served)",
            "VITS Waveform Decoder",
        ],
    }

    return summary
