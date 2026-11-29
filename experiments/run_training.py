"""Phase 1 guard: policy construction is testable, but training is not enabled."""
from pathlib import Path
import argparse
import sys
ROOT = str(Path(__file__).resolve().parents[1])
if ROOT not in sys.path:
    sys.path.insert(0,ROOT)
from src.rl.train import main

if __name__ == '__main__':
    parser=argparse.ArgumentParser(description='PPO training is disabled in Phase 1')
    parser.add_argument('--config',default='config.yaml')
    main(parser.parse_args().config)
