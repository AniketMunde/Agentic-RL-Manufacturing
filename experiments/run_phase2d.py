"""Opt-in frozen Phase2D arm, no automatic conditional progression."""
import argparse,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
if __name__=='__main__':
    from src.rl.phase2d.trainer import main
    parser=argparse.ArgumentParser();parser.add_argument('--protocol',required=True);parser.add_argument('--sha256',required=True)
    parser.add_argument('--arm',required=True,choices=['A','B','C','D','stage4','stage5'])
    args=parser.parse_args();main(args.protocol,args.sha256,args.arm)
