import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
FINETUNE_DIR = REPO_ROOT / "third_party" / "finetune-hf-vits"
for p in (REPO_ROOT, FINETUNE_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
