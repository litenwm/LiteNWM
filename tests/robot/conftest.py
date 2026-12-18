"""Import the same deployment modules as the Go2 launcher."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "deploy" / "v70_go2_orin"))
