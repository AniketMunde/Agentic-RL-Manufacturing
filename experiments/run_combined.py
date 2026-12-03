"""Opt-in local combined campaign, one frozen experiment per invocation."""
import argparse
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.rl.combined.trainer import main

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--protocol',required=True)
    parser.add_argument('--sha256',required=True)
    args=parser.parse_args()
    main(args.protocol,args.sha256)
