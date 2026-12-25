# HKL-VITS: Hybrid Kannada Text-to-Speech

Kannada TTS research code. `facebook/mms-tts-kan` (VITS) is fine-tuned on OpenSLR-79 Kannada (36 speakers),
with a Kannada linguistic branch (HKL) added: a Kannada normaliser + G2P front-end, plus grapheme/phoneme encoders
fused into the MMS text encoder through a zero-gated adapter.

**Status:** code complete and tested; training runs not done yet, so there is **no trained model or result yet**.

**Start here: [CONTRIBUTING.md](CONTRIBUTING.md)**. It covers project status, repository layout, setup, the data
pipeline, training, evaluation, open tasks and project rules.

```bash
# quick check after setup (see CONTRIBUTING.md §5)
pytest tests -q -p no:warnings
python run.py          # web demo at http://localhost:8080 (zero-shot MMS + Kannada normaliser until a run exists)
```

Layout: all code in `src/`, tests in `tests/`, GPU scripts in `scripts/`, the fixed data split in `manifests/`.

Licences: OpenSLR-79 data CC BY-SA 4.0; the MMS base model is CC BY-NC 4.0, and fine-tuned models inherit it.
