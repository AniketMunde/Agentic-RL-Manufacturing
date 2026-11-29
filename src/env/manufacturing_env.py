"""Explicit missions and observation v2. Full/partial access is declared, never privileged silently."""
from __future__ import annotations
from copy import deepcopy
from typing import Any
import gymnasium as gym
from gymnasium import spaces
import numpy as np
from ..domain import OBSERVATION_VERSION, REWARD_VERSION, ControllerAction, EnvironmentState, Scenario, Task, integer
from ..scenarios import generate_scenario, scenario_fingerprint

REWARD_COMPONENTS = {'time': -.1, 'collision': -5., 'pickup': 1., 'delivery': 10.}
GRID_CHANNELS = ('static_occupancy','dynamic_occupancy','remaining_dynamic_lifetime','robot',
                 'active_pickup','active_dropoff','active_navigation_target','pending_pickups')
TASK_FEATURES = ('pickup_row','pickup_col','dropoff_row','dropoff_col','priority','pending','picked','completed','active')
CONTEXT_FEATURES = ('carrying','delivery_fraction','remaining_budget','active_priority',
                    'active_index','elapsed_budget','full_observation','tasks_remaining_fraction')


class ManufacturingEnv(gym.Env):
    metadata = {'render_modes': ['console'], 'render_fps': 4}

    def __init__(self, grid_size=10, num_obstacles=10, num_tasks=3, max_steps=200,
                 dynamic_block_prob=.02, seed=None, *, scenario: Scenario | None=None,
                 observation_mode='full', render_mode=None):
        super().__init__()
        integer(grid_size,'grid_size',2); integer(num_obstacles,'num_obstacles')
        integer(num_tasks,'num_tasks',1); integer(max_steps,'max_steps',1)
        if num_obstacles > grid_size*grid_size-3: raise ValueError('Too many obstacles')
        if observation_mode not in {'full','partial'}: raise ValueError('Invalid observation mode')
        if render_mode not in {None,'console'}: raise ValueError('Only console rendering is supported')
        if isinstance(dynamic_block_prob,bool) or not isinstance(dynamic_block_prob,(int,float)) or not 0 <= dynamic_block_prob <= 1:
            raise ValueError('Invalid dynamic block probability')
        if seed is not None: integer(seed,'seed')
        self._fixed_scenario = deepcopy(scenario)
        self.grid_shape = scenario.grid_shape if scenario else (grid_size,grid_size)
        self.grid_size = self.grid_shape[0]
        self.num_obstacles = len(scenario.static_obstacles) if scenario else num_obstacles
        self.num_tasks = len(scenario.tasks) if scenario else num_tasks
        self.max_steps = scenario.max_steps if scenario else max_steps
        self.observation_mode = scenario.observation_mode if scenario else observation_mode
        self.dynamic_block_prob = dynamic_block_prob
        self.initial_seed = seed; self.render_mode = render_mode
        self.schema_version = f'{OBSERVATION_VERSION}_{self.observation_mode}'
        rows,cols = self.grid_shape
        self.action_space = spaces.Discrete(5)
        self.observation_space = spaces.Dict({
            'grid': spaces.Box(0.,1.,(rows,cols,8),dtype=np.float32),
            'tasks': spaces.Box(0.,1.,(self.num_tasks,9),dtype=np.float32),
            'context': spaces.Box(0.,1.,(8,),dtype=np.float32),
            'schedule': spaces.Box(0.,1.,(self.max_steps,4),dtype=np.float32)})
        self.scenario = None; self.tasks = []; self.obstacles = []; self.dynamic_blocks = {}
        self.robot_pos = (0,0); self.current_task_index = self.step_count = 0; self._done = False
        self._has_reset = False
        self.execution_budget = self.max_steps

    def observation_contract(self) -> dict[str,Any]:
        return {'version':self.schema_version,'dtype':'float32','range':[0,1],
                'shapes':{k:list(v.shape) for k,v in self.observation_space.spaces.items()},
                'grid_channels':GRID_CHANNELS,'task_features':TASK_FEATURES,'context_features':CONTEXT_FEATURES,
                'schedule_features':('birth','row','col','lifetime'),
                'coordinates_normalization':'row/(rows-1), col/(cols-1)',
                'time_normalization':'steps/max_steps','priority_normalization':'priority/3',
                'event_semantics':'birth before action; blocks action indices step..step+lifetime-1',
                'information_access':'same observation for all non-oracle controllers'}

    def reset(self, *, seed=None, options=None):
        if seed is not None: integer(seed,'seed')
        super().reset(seed=seed if seed is not None else self.initial_seed if not self._has_reset else None)
        self._has_reset = True
        options = options or {}
        if set(options)-{'scenario'}: raise ValueError('Unknown reset options')
        supplied = options.get('scenario',self._fixed_scenario)
        if supplied is not None:
            scenario = Scenario.from_dict(supplied.to_dict() if isinstance(supplied,Scenario) else supplied)
            if seed is not None and seed != scenario.seed: raise ValueError('Cannot override an explicit scenario seed')
        else:
            scenario = generate_scenario(grid_shape=self.grid_shape,num_obstacles=self.num_obstacles,
                num_tasks=self.num_tasks,max_steps=self.max_steps,dynamic_block_prob=self.dynamic_block_prob,
                seed=int(self.np_random.integers(0,2**31)),observation_mode=self.observation_mode)
        if (scenario.grid_shape != self.grid_shape or len(scenario.tasks) != self.num_tasks
                or scenario.max_steps != self.max_steps or scenario.observation_mode != self.observation_mode):
            raise ValueError('Scenario changes observation contract; construct a matching environment')
        self.scenario = scenario; self.robot_pos = scenario.initial_robot
        self.obstacles = list(scenario.static_obstacles); self.tasks = deepcopy(list(scenario.tasks))
        self.dynamic_blocks = {}; self.current_task_index = self.step_count = 0; self._done = False
        self.execution_budget = self.max_steps
        return self._compute_observation(),self._info()

    def _get_current_task(self) -> Task | None:
        return self.tasks[self.current_task_index] if self.current_task_index < len(self.tasks) else None

    def snapshot(self) -> EnvironmentState:
        if self.scenario is None: raise RuntimeError('Reset the environment first')
        return EnvironmentState(self.scenario.scenario_id,self.scenario.mission_id,self.grid_shape,self.robot_pos,
            tuple(self.obstacles),tuple((x,y,expiry) for (x,y),expiry in sorted(self.dynamic_blocks.items())),
            tuple(deepcopy(self.tasks)),self.current_task_index,self.step_count,self.max_steps,self.execution_budget,
            scenario_fingerprint(self.scenario))

    def set_execution_budget(self, limit):
        integer(limit,'execution_budget',1)
        if not self.step_count <= limit <= self.max_steps:
            raise ValueError('Execution budget must cover elapsed steps and not exceed scenario budget')
        self.execution_budget = limit

    def restore_state(self, scenario: Scenario, state: EnvironmentState) -> None:
        if state.scenario_sha256 != scenario_fingerprint(scenario):
            raise ValueError('State fingerprint does not match the exact scenario')
        if (state.scenario_id,state.mission_id,state.grid_shape,state.max_steps) != (
                scenario.scenario_id,scenario.mission_id,scenario.grid_shape,scenario.max_steps):
            raise ValueError('State belongs to another scenario')
        if state.static_obstacles != scenario.static_obstacles or len(state.tasks) != len(scenario.tasks):
            raise ValueError('State topology/tasks differ from scenario')
        for a,b in zip(scenario.tasks,state.tasks):
            if (a.task_id,a.item,a.pickup,a.dropoff,a.priority) != (b.task_id,b.item,b.pickup,b.dropoff,b.priority):
                raise ValueError('State changed task identity')
        for x,y,expiry in state.dynamic_blocks:
            if not (0 <= x < self.grid_shape[0] and 0 <= y < self.grid_shape[1]) or (x,y) in scenario.static_obstacles or expiry < state.step_count:
                raise ValueError('Invalid restored block')
        expected = {}
        for event in scenario.dynamic_events:
            expiry=event.step+event.lifetime-1
            if event.step <= state.step_count <= expiry:
                expected[event.cell]=max(expected.get(event.cell,0),expiry)
        if {(x,y):expiry for x,y,expiry in state.dynamic_blocks} != expected:
            raise ValueError('Restored occupancy does not match the scenario event clock')
        self.reset(options={'scenario':scenario})
        self.robot_pos = state.robot_pos; self.tasks = deepcopy(list(state.tasks))
        self.current_task_index = state.current_task_index; self.step_count = state.step_count
        self.execution_budget = state.execution_budget if state.execution_budget is not None else self.max_steps
        self.dynamic_blocks = {(x,y):expiry for x,y,expiry in state.dynamic_blocks}
        self._done = self.current_task_index == len(self.tasks) or self.step_count >= self.execution_budget

    def _info(self, **extra):
        task = self._get_current_task()
        return {'scenario_id':self.scenario.scenario_id,'mission_id':self.scenario.mission_id,
                'step_count':self.step_count,'tasks_remaining':len(self.tasks)-self.current_task_index,
                'tasks_completed':self.current_task_index,'total_tasks':len(self.tasks),
                'active_task_id':task.task_id if task else None,'observation_schema':self.schema_version,
                'reward_version':REWARD_VERSION,**extra}

    def _compute_observation(self):
        rows,cols = self.grid_shape; grid = np.zeros((rows,cols,8),np.float32)
        for x,y in self.obstacles: grid[x,y,0] = 1
        for (x,y),expiry in self.dynamic_blocks.items():
            grid[x,y,1] = 1
            if self.observation_mode == 'full': grid[x,y,2] = max(0,expiry-self.step_count)/self.max_steps
        grid[self.robot_pos[0],self.robot_pos[1],3] = 1
        features = np.zeros((self.num_tasks,9),np.float32); task = self._get_current_task()
        for i,t in enumerate(self.tasks):
            features[i] = (t.pickup[0]/(rows-1),t.pickup[1]/(cols-1),t.dropoff[0]/(rows-1),t.dropoff[1]/(cols-1),
                           t.priority/3,t.status=='pending',t.status=='picked',t.status=='completed',i==self.current_task_index)
            if t.status == 'pending': grid[t.pickup[0],t.pickup[1],7] = 1
        carrying = bool(task and task.status == 'picked')
        if task:
            grid[task.pickup[0],task.pickup[1],4] = 1; grid[task.dropoff[0],task.dropoff[1],5] = 1
            target = task.dropoff if carrying else task.pickup; grid[target[0],target[1],6] = 1
        context = np.array([carrying,self.current_task_index/self.num_tasks,
            max(0,self.execution_budget-self.step_count)/self.max_steps,task.priority/3 if task else 0,
            self.current_task_index/self.num_tasks,self.step_count/self.max_steps,self.observation_mode=='full',
            (self.num_tasks-self.current_task_index)/self.num_tasks],np.float32)
        schedule = np.zeros((self.max_steps,4),np.float32)
        if self.observation_mode == 'full' and self.scenario:
            for e in self.scenario.dynamic_events:
                if e.step > self.step_count: schedule[e.step-1] = (1,e.cell[0]/(rows-1),e.cell[1]/(cols-1),e.lifetime/self.max_steps)
        return {'grid':grid,'tasks':features,'context':context,'schedule':schedule}

    def step(self, action):
        if self.scenario is None or self._done: raise RuntimeError('reset required before stepping a new/finished episode')
        if isinstance(action,bool) or not isinstance(action,(int,np.integer)) or not self.action_space.contains(int(action)):
            raise ValueError(f'Invalid action: {action!r}')
        action = ControllerAction(int(action)); self.step_count += 1
        self.dynamic_blocks = {p:expiry for p,expiry in self.dynamic_blocks.items() if expiry >= self.step_count}
        for event in self.scenario.dynamic_events:
            if event.step == self.step_count:
                self.dynamic_blocks[event.cell] = max(self.dynamic_blocks.get(event.cell,0),event.step+event.lifetime-1)
        dx,dy = ((-1,0),(1,0),(0,-1),(0,1),(0,0))[action]
        x,y = self.robot_pos; target = (x+dx,y+dy)
        bounds = not (0 <= target[0] < self.grid_shape[0] and 0 <= target[1] < self.grid_shape[1])
        # A scheduled birth under the robot does not create a collision for staying/egress.
        collision = bool(bounds or (target != self.robot_pos and (target in self.obstacles or target in self.dynamic_blocks)))
        if not collision: self.robot_pos = target
        components = {'time':-.1,'collision':-5. if collision else 0.,'pickup':0.,'delivery':0.}
        task = self._get_current_task()
        if task and task.status == 'pending' and self.robot_pos == task.pickup:
            task.status = 'picked'; components['pickup'] = 1.
        elif task and task.status == 'picked' and self.robot_pos == task.dropoff:
            task.status = 'completed'; self.current_task_index += 1; components['delivery'] = 10.
        terminated = self.current_task_index == len(self.tasks)
        truncated = self.step_count >= self.execution_budget and not terminated; self._done = terminated or truncated
        reason = ('success' if terminated else
                  ('runner_budget' if self.execution_budget < self.max_steps else 'environment_budget') if truncated else 'running')
        return self._compute_observation(),float(sum(components.values())),bool(terminated),bool(truncated),self._info(
            collision=collision,reward_components=components,success=terminated,termination_reason=reason)

    def render(self, mode='console'):
        if mode != 'console': raise ValueError('Only console rendering is supported')
        grid = np.full(self.grid_shape,'.',dtype='<U1')
        for p in self.obstacles: grid[p] = '#'
        for p in self.dynamic_blocks: grid[p] = 'X'
        task = self._get_current_task()
        if task: grid[task.pickup] = 'P'; grid[task.dropoff] = 'D'
        grid[self.robot_pos] = 'R'; print('\n'.join(''.join(row) for row in grid))

    def close(self):
        pass
