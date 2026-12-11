# Gold sets and targeted test set (annotator instructions)

**Status: DRAFT. Every row is `UNVERIFIED` until a native Kannada speaker checks it.**
Unverified rows are never used for reported numbers (`frontend_eval.py` and `asr_cer.py` refuse them
unless `--allow-unverified` is passed for debugging).

These files are machine drafts made by `make_drafts.py`. The `proposed*` columns come from the current
front-end, so they **cannot** be used as the answer key. That would grade the system against itself.
The annotator writes the answer key.

| File | Rows | What the annotator does |
|---|---|---|
| `normalizer_gold.tsv` | ~150 | For each `raw`, write the correct spoken Kannada in `expected`. Copy `proposed` only if it is exactly right. Set `status` = `VERIFIED`. Use `note` for alternatives (e.g. "ಶೇಕಡಾ ಇಪ್ಪತ್ತೈದು / ಇಪ್ಪತ್ತೈದು ಶೇಕಡಾ both OK"). |
| `g2p_gold.tsv` | 300 | For each `word`, write the phone sequence in `expected` using the phone set in `../../kannada_frontend/g2p.py` (space-separated, e.g. `k a n n a ɖ a`). Mark words where the written form is not how it is pronounced. |
| `targeted_testset.tsv` | ~170 | Check that `raw_text` is natural, correct Kannada (fix it if not). Write how it should be **read aloud** in `expected_normalized_text`. Set `status` = `VERIFIED`. |
| `../data/transcript_fixes.tsv` | 74 | Listen to `wav_path` and write in `cleaned` what the speaker **actually said** (digits, acronyms). Set `status` = `VERIFIED`. These fix training labels only. |

Re-running `make_drafts.py` keeps `VERIFIED` rows and only regenerates the others.

Tip: open the TSVs in LibreOffice Calc or Google Sheets with **UTF-8, tab-separated**, and save them back in the same format.
