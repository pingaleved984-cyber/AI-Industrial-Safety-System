import sys
from pathlib import Path

DETECTION = Path(__file__).resolve().parent.parent / "detection"
sys.path.insert(0, str(DETECTION))
