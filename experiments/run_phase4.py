import argparse,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['prepare','benchmark','finish']);action=parser.parse_args().action
    import torch
    torch.set_num_threads(1)
    from src.rl.phase4.service import RAW
    RAW.mkdir(parents=True,exist_ok=True);lock=RAW/'ACTIVE.lock'
    with lock.open('x') as stream:stream.write(action)
    try:
        if action=='finish':
            from src.rl.phase4.finish import run
        else:
            from src.rl.phase4.benchmark import prepare,run
            if action=='prepare':run=prepare
        run()
    finally:lock.unlink()
