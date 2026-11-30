"""Deterministic Phase 1 fixtures. Training is prohibited throughout the suite."""
import sys
from pathlib import Path
import pytest
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
import torch
torch.set_num_threads(1)
from src.domain import Scenario,Task
from src.service import ExecutionService


def pytest_addoption(parser):
    parser.addoption('--research-archive',default=None,
        help='Optional path to the unchanged private research checkout for original artifact preservation checks')


@pytest.fixture(autouse=True)
def prohibit_training(monkeypatch):
    from stable_baselines3 import PPO
    def forbidden(*args,**kwargs):
        pytest.fail('PPO.learn is unauthorized during Phase 1')
    monkeypatch.setattr(PPO,'learn',forbidden)


@pytest.fixture
def scenario():
    return Scenario('dev-test',(3,3),(0,0),(),(Task('t1','A',(0,1),(0,2)),),10,seed=7)


@pytest.fixture
def config(tmp_path):
    # Deliberately not a trained checkpoint: rejection must happen before load.
    historical_fixture=tmp_path/'unversioned_fixture.zip'
    historical_fixture.write_bytes(b'Synthetic unversioned checkpoint fixture; never deserialized')
    return {'env':{'grid_size':3,'num_obstacles':0,'num_tasks':1,'max_steps':10,
                   'dynamic_block_prob':0.,'observation_mode':'full','initial_robot':[0,0]},
            'rl':{'n_envs':2,'seed':42,'model_path':str(historical_fixture)},
            'agent':{'max_retries':10},
            'locations':{'Storage A':[0,1],'Assembly B':[0,2],'Inspection C':[2,2],'Warehouse D':[2,0],
                         'storage':[0,1],'assembly':[0,2]}}


@pytest.fixture
def service(config,tmp_path):
    return ExecutionService(config,run_root=tmp_path/'runs')
