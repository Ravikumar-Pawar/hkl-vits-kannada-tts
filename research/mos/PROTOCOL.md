# Listening test protocol (MOS + CMOS) — fixed before data collection

**Status:** design frozen 2026-11-12 (PLAN §P1.8). Any change after the first listener starts must be
logged in CLAUDE.md § Decisions with the reason.

## Systems and material
- **MOS (naturalness, 1–5):** GT (real recordings), S0 (zero-shot MMS, raw text), S1 (plain fine-tune),
  S2 (HKL-VITS). For S1/S2, use the seed whose **validation** loss is lowest (never chosen on test results).
- **Sentences:** 40 sentences from the OpenSLR-79 **test** split, sampled with seed 1234 to be 3–10 s long and to
  cover as many speakers as possible. Trained systems use the reference speaker's id.
- **Design:** Latin square with 4 listener groups. Each listener rates each of the 40 sentences exactly once,
  10 per system, so no listener hears the same sentence twice in MOS. Every system is rated on all 40 sentences
  across groups. The order is randomised per listener.
- **CMOS (S2 vs S1, −3…+3):** 15 further test sentences (disjoint from the MOS set), with A/B order randomised per
  pair. Score = how B compares with A, then re-signed so that **positive = S2 better**.
- **Levels:** all stimuli are RMS-normalised to the same level (−23 dBFS RMS), 16 kHz, 16-bit.
- **Blindness:** files are named with random ids; the key (`private/key.json`) is never put on the website.

## Listeners
- 15–20 native Kannada speakers (self-reported), adults, with headphones preferred; recorded: native/L2,
  age band, headphones yes/no, region (optional free text). No names or e-mails are stored in the response file.
- Consent page shown first (`site/index.html`, text in `consent.md`); no consent means no test.

## Attention checks and exclusion rule (pre-registered)
Two hidden check items are mixed into the MOS part:
- **low anchor:** a GT recording mixed with white noise at 0 dB SNR. Expected: rated 1 or 2.
- **high anchor:** a clean GT recording of a sentence that is not in the MOS set. Expected: rated 3, 4 or 5.

A listener is **excluded** if the low anchor is rated ≥ 3 **or** the high anchor is rated ≤ 2, **or** fewer than
90 % of the MOS items are answered. Excluded listeners are counted and reported (N kept / N removed).

## Analysis (`analyze_mos.py`)
- MOS per system: mean with 95 % CI from a bootstrap over **listeners and sentences** (two-way clustered,
  10,000 resamples); also the plain per-rating mean ± 1.96·SE.
- Pairwise S2 vs S1 and S1 vs S0 on MOS: Wilcoxon signed-rank on per-sentence mean scores; Holm correction.
- CMOS: mean with bootstrap CI; Wilcoxon signed-rank against 0.
- Anonymised raw responses are copied to `results/mos/responses_anonymised.json`.
