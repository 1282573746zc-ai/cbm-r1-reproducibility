from pathlib import Path
import os
ROOT = Path(__file__).resolve().parents[1]
BUILD = Path(os.environ.get("CBM_BUILD", ROOT / "build")).resolve()
UCI_RAW = ROOT / "data" / "uci_raw.xlsx"
GX_RAW = ROOT / "data" / "guangxi_strength.xlsx"
UCI = ROOT / "data" / "uci_model.xlsx"
GX = ROOT / "data" / "guangxi_model.xlsx"
FRONT = Path(os.environ.get("CBM_RANDOM_FRONTS", ROOT / "archives" / "random")).resolve()
REF = ROOT / "reference"

