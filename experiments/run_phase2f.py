"""Opt-in bounded Phase2F actions; never starts research on import."""
import argparse,importlib,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['prepare-a','dagger','evaluate-a','prepare-b','world-data','world-train','world-eval','finish'])
    action=parser.parse_args().action
    import torch
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    from src.rl.phase2f.common import lock
    routes={'prepare-a':('dagger','prepare'),'dagger':('dagger','train'),'evaluate-a':('dagger','evaluate_all'),
        'prepare-b':('world','prepare'),'world-data':('world','collect'),'world-train':('world','train'),
        'world-eval':('world','evaluate_all'),'finish':('finalize','finish')}
    module,function=routes[action]
    with lock():getattr(importlib.import_module('src.rl.phase2f.'+module),function)()
