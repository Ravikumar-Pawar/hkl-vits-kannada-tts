# legacy/ (retired code, kept for the record)

Moved here on 2026-11-12 (PLAN.md §P1.4e). **Nothing in the app, training or evaluation imports these files.**

| File | Why it was retired |
|---|---|
| `training_random_input.py` (was `app/pipelines/training.py`) | `HKLTrainerModel` fed `torch.randn` into the encoder and minimised `features.mean()`; no audio target. Produced the published `hkl_vits_epoch_10.pt`, whose MMS weights are identical to public `facebook/mms-tts-kan` (see `../verification/VERIFICATION_REPORT.md`). |
| `hkl_training_loop.py` (was `app/pipelines/hkl_training_loop.py`) | Same audio-free objective. |
| `generate_model.py` (was repo root) | Entry point for the above. |
| `hkl_model_loader.py` (was `app/services/`) | Fully commented-out loader for the old checkpoint. |

The two notebooks (`hkl_vits_kannada_tts_20261111.ipynb`, `docs/report/hkl_vits_kannada_tts_20260623.ipynb`) are also superseded:
their front-end was ported to `kannada_frontend/`, and their training ideas are reproduced as
ablation **A6** in `research/hkl/train_hkl.py` (frozen MMS + embedding injection, trained with real VITS losses).

Current code: `kannada_frontend/` (normalizer, G2P), `research/hkl/` (model, training, synthesis),
`research/data/` (data pipeline), `research/eval/` (metrics).
