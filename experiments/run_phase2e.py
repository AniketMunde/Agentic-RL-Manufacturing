"""Explicit Phase 2E phases; no learning on import or without an action."""
import argparse
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.rl.phase2e.study import execute

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['prepare','data','train','finish'])
    execute(parser.parse_args().action)
