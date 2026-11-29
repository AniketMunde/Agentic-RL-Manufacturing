"""Phase-1 compatible model construction and all-vector-slot monitoring.

No training entry point is enabled during Phase 1. build_training_model constructs
an untrained policy for contract validation; it never calls learn or saves weights.
"""
from __future__ import annotations
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from ..domain import integer
from ..env import ManufacturingEnv


class RewardTrackerCallback(BaseCallback):
    def __init__(self):
        super().__init__()
        self.episode_rewards = []
        self.episode_statistics = []
        self._returns = self._lengths = self._collisions = None

    def _on_step(self):
        rewards, dones = self.locals.get('rewards'), self.locals.get('dones')
        if rewards is None or dones is None:
            raise ValueError('Callback requires rewards and dones arrays')
        rewards = np.asarray(rewards, dtype=float).reshape(-1)
        dones = np.asarray(dones, dtype=bool).reshape(-1)
        if rewards.shape != dones.shape or not len(rewards):
            raise ValueError('Vector rewards/dones shapes disagree')
        if self._returns is None:
            self._returns = np.zeros(len(rewards))
            self._lengths = np.zeros(len(rewards), dtype=int)
            self._collisions = np.zeros(len(rewards), dtype=int)
        if len(self._returns) != len(rewards):
            raise ValueError('Vector environment count changed mid-rollout')
        infos = self.locals.get('infos', [{} for _ in rewards])
        if len(infos) != len(rewards):
            raise ValueError('Vector info count mismatch')
        self._returns += rewards
        self._lengths += 1
        for i, info in enumerate(infos):
            self._collisions[i] += int(info.get('collision', False))
            if dones[i]:
                episode = info.get('episode', {})
                row = {'environment_index':i, 'global_timestep':int(self.num_timesteps),
                       'episode_return':float(episode.get('r', self._returns[i])),
                       'episode_length':int(episode.get('l', self._lengths[i])),
                       'tasks_completed':int(info.get('tasks_completed', 0)),
                       'success':bool(info.get('success', False)), 'collisions':int(self._collisions[i]),
                       'termination_reason':info.get('termination_reason', 'unspecified')}
                self.episode_statistics.append(row)
                self.episode_rewards.append(row['episode_return'])
                self._returns[i] = self._lengths[i] = self._collisions[i] = 0
        return True


def build_envs(config):
    n_envs = integer(config['rl'].get('n_envs',1), 'n_envs',1)
    base_seed = integer(config['rl'].get('seed',42), 'seed')
    env_config = dict(config['env'])
    env_config.pop('initial_robot',None)
    def factory(rank):
        return lambda: Monitor(ManufacturingEnv(**env_config,seed=base_seed+rank),
                               info_keywords=('tasks_completed','success','termination_reason'))
    vector = DummyVecEnv([factory(i) for i in range(n_envs)])
    vector.seed(base_seed)
    return vector


def build_training_model(config):
    vector = build_envs(config)
    settings = config['rl']
    return PPO('MultiInputPolicy', vector, learning_rate=settings.get('learning_rate',3e-4),
               gamma=settings.get('gamma',.99), gae_lambda=settings.get('gae_lambda',.95),
               seed=settings.get('seed',42), device='cpu', verbose=0)


def main(config_path='config.yaml', *, phase2_authorization=None, protocol_sha256=None):
    if phase2_authorization is None or protocol_sha256 is None:
        raise RuntimeError('PPO training is disabled without explicit Phase 2 authorization and a frozen protocol SHA-256.')
    from .phase2.pilot import launch
    return launch(config_path, protocol_sha256, phase2_authorization)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Training disabled during Phase 1')
    parser.add_argument('--config',default='config.yaml')
    main(parser.parse_args().config)
