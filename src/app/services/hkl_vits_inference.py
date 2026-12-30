"""
HKL-VITS Hybrid Kannada TTS: inference service for the web app.

Uses the same ``research.hkl.synthesize.Synthesizer`` as the evaluation pipeline, so the demo
plays exactly what the paper measures.

Which model is served:
  * ``HKL_CHECKPOINT`` env var or ``HKLConfig.checkpoint_path`` pointing to a trained checkpoint
    directory (``results/runs/<run_id>/best``)  ->  the trained HKL-VITS (or S1) model;
  * otherwise a trained model placed in the ``model/`` folder (if there are several: the HKL model that finished training last);
  * otherwise -> zero-shot ``facebook/mms-tts-kan`` with the Kannada normalizer (system S0n), and
    ``/api/model-summary`` says so explicitly. The old ``checkpoints/hkl_vits_epoch_10.pt`` is never
    loaded (its MMS weights are the unmodified public model, see ../verification/).
"""
import json
import os
import time
from pathlib import Path

from app.config.hkl_config import HKLConfig
from app.config.logger import setup_logger
from research.hkl.synthesize import MMS_REVISION, Synthesizer, utterance_seed

logger = setup_logger(name=__name__)

MODEL_DIR = Path(__file__).resolve().parents[3] / "model"  # <repo>/model


def find_model(model_dir: Path = MODEL_DIR):
    """Trained model below ``model_dir``, or None. Works for model/<run>/best and model/best.
    Of several, HKL models come first, then the one that finished training last."""
    def rank(best: Path):
        config, info = best / "config.json", best.parent / "run_info.json"
        hkl = config.exists() and json.loads(config.read_text(encoding="utf-8")).get("hkl_enabled", False)
        finished = json.loads(info.read_text(encoding="utf-8")).get("finished") if info.exists() else None
        saved = time.localtime((best / "model.safetensors").stat().st_mtime)
        return bool(hkl), finished or time.strftime("%Y-%m-%d %H:%M:%S", saved), str(best)

    found = [w.parent for w in model_dir.rglob("model.safetensors")
             if w.parent.name != "last" and not w.parent.name.startswith("checkpoint-")]
    if not found:
        return None
    newest = max(found, key=rank)
    if not (newest / "config.json").exists() or not any((d / "vocab.json").exists() for d in (newest, newest.parent)):
        raise RuntimeError(f"The model in {newest} is not complete. Copy the whole run folder into model/, not only best/.")
    return str(newest)


class HKLVITSInference:
    def __init__(self, synth: Synthesizer, config: HKLConfig, served: str):
        self.synth = synth
        self.config = config
        self.model = synth.model
        self.device = synth.device
        self.served = served
        self.config.sample_rate = synth.sampling_rate
        logger.info("HKLVITSInference ready (%s) on %s", served, self.device)

    @classmethod
    def load(cls):
        config = HKLConfig()
        device = config.get_device()
        ckpt = os.environ.get("HKL_CHECKPOINT") or config.checkpoint_path or find_model()
        if ckpt and Path(ckpt).is_dir() and (Path(ckpt) / "config.json").exists():
            logger.info("Loading trained checkpoint %s", ckpt)
            synth = Synthesizer.from_checkpoint(ckpt, device=device)
            served = f"trained checkpoint: {ckpt}"
        else:
            logger.warning("No trained checkpoint directory found (%s); serving zero-shot MMS + normalizer (S0n)", ckpt)
            synth = Synthesizer.from_mms(config.mms_model_name, MMS_REVISION, device=device)
            served = f"zero-shot {config.mms_model_name} + Kannada normalizer (baseline S0n, not HKL)"
        return cls(synth, config, served)

    def synthesize(self, text: str, speaker: str = None):
        res = self.synth.synthesize(text, speaker=speaker, normalize=self.config.normalize_before_inference,
                                    seed=utterance_seed(text))
        if self.config.verbose:
            logger.info("normalized: %s | %.2fs audio in %.3fs", res.normalized_text, res.seconds, res.latency_s)
        return res.waveform
