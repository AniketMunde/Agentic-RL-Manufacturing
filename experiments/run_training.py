"""Phase 1 guard: policy construction is testable, but training is not enabled."""
from pathlib import Path
import argparse
import sys
ROOT = str(Path(__file__).resolve().parents[1])
if ROOT not in sys.path:
    sys.path.insert(0,ROOT)
from src.rl.train import main

if __name__ == '__main__':
    parser=argparse.ArgumentParser(description='Training requires a hash-bound Phase 2 protocol and explicit authorization')
    parser.add_argument('--config',default='config.yaml')
    parser.add_argument('--phase2-authorization')
    parser.add_argument('--protocol-sha256')
    args=parser.parse_args()
    main(args.config,phase2_authorization=args.phase2_authorization,protocol_sha256=args.protocol_sha256)
