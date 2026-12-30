"""
HKL-VITS Hybrid Kannada TTS: inference service for the web app.

Uses the same ``research.hkl.synthesize.Synthesizer`` as the evaluation pipeline, with
pauses added at punctuation marks (``Synthesizer.speak``); the evaluation scores the speech without them.

Which model is served:
  * ``HKL_CHECKPOINT`` env var or ``HKLConfig.checkpoint_path`` pointing to a trained checkpoint
    directory (``results/runs/<run_id>/best``)  ->  the trained HKL-VITS (or S1) model;
  * otherwise the trained model in the ``model/`` folder (put there by ``scripts/use_model.py``);
  * otherwise -> zero-shot ``facebook/mms-tts-kan`` with the Kannada normalizer (system S0n), and
    ``/api/model-summary`` says so explicitly. The old ``checkpoints/hkl_vits_epoch_10.pt`` is never
    loaded (its MMS weights are the unmodified public model, see ../verification/).
"""
import os
from pathlib import Path

from app.config.hkl_config import HKLConfig
from app.config.logger import setup_logger
from research.hkl.synthesize import MMS_REVISION, Synthesizer, utterance_seed

logger = setup_logger(name=__name__)

MODEL_DIR = Path(__file__).resolve().parents[3] / "model"  # <repo>/model


def find_model(model_dir: Path = MODEL_DIR):
    """The model folder if it holds a trained model (see scripts/use_model.py), else None."""
    if not (model_dir / "model.safetensors").exists():
        if any(model_dir.rglob("model.safetensors")):
            raise RuntimeError(f"{model_dir} holds a run folder. Install it with: python scripts/use_model.py <run folder or zip file>")
        return None
    missing = [f for f in ("config.json", "vocab.json", "speaker_map.json") if not (model_dir / "config" / f).exists()]
    if missing:
        raise RuntimeError(f"{model_dir / 'config'} is not complete, missing: {', '.join(missing)}. Run scripts/use_model.py again.")
    return str(model_dir)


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
        if ckpt and any((Path(ckpt) / f).exists() for f in ("config.json", "config/config.json")):
            logger.info("Loading trained checkpoint %s", ckpt)
            synth = Synthesizer.from_checkpoint(ckpt, device=device)
            served = f"trained checkpoint: {ckpt}"
        else:
            logger.warning("No trained checkpoint directory found (%s); serving zero-shot MMS + normalizer (S0n)", ckpt)
            synth = Synthesizer.from_mms(config.mms_model_name, MMS_REVISION, device=device)
            served = f"zero-shot {config.mms_model_name} + Kannada normalizer (baseline S0n, not HKL)"
        return cls(synth, config, served)

    def synthesize(self, text: str, speaker: str = None):
        res = self.synth.speak(text, speaker=speaker, normalize=self.config.normalize_before_inference,
                                    seed=utterance_seed(text))  # pauses at . , : ; ? !
        if self.config.verbose:
            logger.info("normalized: %s | %.2fs audio in %.3fs", res.normalized_text, res.seconds, res.latency_s)
        return res.waveform
