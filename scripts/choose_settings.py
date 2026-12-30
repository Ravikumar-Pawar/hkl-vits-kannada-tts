"""Choose how much of MMS stays unchanged in the full training, from the four finished trial runs.

    python scripts/choose_settings.py            # prints "audio" or "voice"; exit code 3 if neither is good enough

The rule uses validation sentences only. A setting passes if, for S1 and for S2, the character error rate (CER) of the
later validations is at most MAX_RISE above the CER before training. "audio" lets more of MMS learn, so it comes first.
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

MAX_RISE = 0.03     # 3 percentage points
RUNS = Path(__file__).resolve().parents[1] / "results" / "runs"


def rise(val_log: Path) -> float:
    """Mean CER of the last two validations minus the CER at step 0."""
    with open(val_log, encoding="utf-8", newline="") as f:
        cer = {int(r["step"]): float(r["val_cer"]) for r in csv.DictReader(f)}
    later = [cer[s] for s in sorted(cer) if s > 0][-2:]
    if 0 not in cer or len(later) < 2:
        raise ValueError(f"{val_log}: needs the validation at step 0 and two later ones")
    return sum(later) / 2 - cer[0]


def choose(runs: Path = RUNS) -> str | None:
    for setting in ("audio", "voice"):
        rises = {s: rise(runs / f"trial_{s}_{setting}" / "val_log.csv") for s in ("S1", "S2")}
        passed = all(r <= MAX_RISE for r in rises.values())
        print(f"{setting}: CER change " + ", ".join(f"{s} {100 * r:+.1f} points" for s, r in rises.items())
              + f" (allowed: +{100 * MAX_RISE:.0f}) -> {'passed' if passed else 'not good enough'}", file=sys.stderr)
        if passed:
            return setting
    return None


if __name__ == "__main__":
    setting = choose()
    if setting is None:
        sys.exit(3)
    print(setting)
