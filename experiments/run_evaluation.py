"""CLI adapter to the shared evaluation service; no independent episode loop."""
from pathlib import Path
import runpy
import sys

ROOT = str(Path(__file__).resolve().parents[1])
if ROOT not in sys.path:
    sys.path.insert(0,ROOT)

if __name__ == '__main__':
    runpy.run_module('src.rl.evaluate',run_name='__main__')
