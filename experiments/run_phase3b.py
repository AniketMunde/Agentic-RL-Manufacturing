import argparse,importlib,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
if __name__=='__main__':
    parser=argparse.ArgumentParser(description='Explicit bounded Phase3B actions; no policy training')
    parser.add_argument('action',choices=['diagnose','prepare','data','train','evaluate','planning','finish']);action=parser.parse_args().action
    import torch
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    from src.rl.phase3b.common import lock
    module,function={'diagnose':('study','diagnose'),'prepare':('study','prepare'),'data':('study','collect'),'train':('study','train'),
        'evaluate':('evaluate','run'),'planning':('planning','run'),'finish':('finish','run')}[action]
    with lock():getattr(importlib.import_module('src.rl.phase3b.'+module),function)()
