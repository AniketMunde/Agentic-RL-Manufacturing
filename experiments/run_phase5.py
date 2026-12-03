"""Explicit one-shot final evaluation; never imports a learning command."""
import argparse,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','benchmark','demo']);args=p.parse_args()
    import torch
    torch.set_num_threads(1)
    from src.rl.phase5.benchmark import RAW,prepare,run
    RAW.mkdir(parents=True,exist_ok=True);lock=RAW/'ACTIVE.lock'
    with lock.open('x') as stream:stream.write(args.action)
    try:
        if args.action=='demo':
            from src.rl.phase5.demo import record
            record()
        else:(prepare if args.action=='prepare' else run)()
    finally:lock.unlink()
