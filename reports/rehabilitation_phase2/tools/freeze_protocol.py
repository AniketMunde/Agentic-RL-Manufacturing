"""One-shot preregistration. Run only after baseline review and before PPO.learn."""
from dataclasses import asdict
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
from src.rl.phase2.curriculum import STAGES, ROLES, seed_for
from src.rl.phase2.protocol import AUTHORIZATION, source_hash, sha256

report=ROOT/'reports/rehabilitation_phase2'
evidence=report/'evidence'
campaign=json.loads((evidence/'campaign_location.json').read_text())['path']
baseline=json.loads((evidence/'baselines.json').read_text())
sources=[p for p in (ROOT/'src').rglob('*.py') if 'tests' not in p.parts]
sources.append(ROOT/'experiments/run_training.py')
protocol={
 'phase':2,'version':'phase2_reference_pilot_v1','authorization':AUTHORIZATION,
 'frozen_at_utc':datetime.now(timezone.utc).isoformat(),'phase1_commit':'7647441848da0ba4bcccc0dc65cf8e5001e1b3d3',
 'research_questions':['Can feedforward PPO learn explicit single-goal movement within a small CPU budget?',
  'Does behavior improve over random and untrained policies without A* fallback?',
  'If navigation passes, does initialized transfer learn pickup-plus-delivery?',
  'Which historical failure mechanisms are established versus still confounded?'],
 'hypotheses':['Observable goals are necessary to remove reproduced aliasing, but not proven sufficient for learning.',
  'Frequent short rollouts and all-slot diagnostics will reveal exploration or stationary failure.',
  'Reward v1 favors efficient success but can favor waiting over unsuccessful collisions.',
  'Empty-grid ordered-pair generalization may remain difficult under 24,576 transitions.'],
 'primary_metrics':['validation success per training seed','delivery completion fraction'],
 'secondary_metrics':['collisions per action','steps all and success-only','timeout fraction','static path efficiency on successes',
   'recovery events','action histogram/stay fraction','goal-distance progression','oscillation','inference latency',
   'external reward_v1','execution steps/collision costs','entropy/value/policy losses/KL/clip/explained variance',
   'training throughput/CPU/wall/peak working set'],
 'training_seeds':[101,202,303],'validation_seeds':{str(s):[seed_for(s,'validation',i) for i in range(100)] for s in STAGES},
 'scenario_roles':list(ROLES),'scenario_generator':'phase2_curriculum_v1','curriculum':{str(s):asdict(v) for s,v in STAGES.items()},
 'separation':'Stage1 ordered start-goal pairs disjoint; Stage2 hash-partitioned robot/pickup/dropoff triples; Stages3-5 horizontal training versus vertical validation walls. Empty-map layout overlap is unavoidable and disclosed.',
 'observation':'Accepted v2 full float32 Dict. All controllers see equal public future schedules. Stage1 starts carrying; fixed H=40 for stages1-2, effective budget24 then40. No predictive-learning claim.',
 'reward_variant':'reward_v1','reward_parameters':{'time':-.1,'collision':-5.,'pickup':1.,'delivery':10.},
 'reward_experiments':'Potential-based Manhattan shaping implemented and arithmetically tested only; no shaped PPO run in this protocol.',
 'ppo':{'policy':'MultiInputPolicy','architecture':{'pi':[64,64],'vf':[64,64],'activation':'Tanh','extractor':'CombinedExtractor with per-key Flatten'},
   'n_envs':4,'n_steps':128,'batch_size':64,'n_epochs':10,'learning_rate':.0003,'gamma':.99,'gae_lambda':.95,
   'ent_coef':0.,'clip_range':.2,'vf_coef':.5,'max_grad_norm':.5,'target_kl':.03},
 'stage_budgets':{'1':24576,'2':40960},'max_collected_timesteps':200000,
 'planned_maximum_if_both_stages_run':196608,'rollout_granularity':512,'validation_interval':4096,
 'validation_schedule_stage1':[0,4096,8192,12288,16384,20480,24576],
 'checkpoint_selection':'Validation lexicographic max success, completion, fewer collisions, fewer all-episode steps, then earliest collected timestep. Zero-step checkpoint ineligible. All checkpoints retained. Repeated selection makes intervals descriptive, not confirmatory.',
 'stage_progression':'Stage2 only when all three independently trained stage1 seeds have selected validation success >=98/100. Stage2 warm-starts each same-seed selected stage1 policy/optimizer, new transition counter. No stage3-5 PPO training.',
 'acceptance':{'D_learning_sanity':'All three selected Stage1 policies >=80/100 and >=20 percentage points above random validation (46/100).',
   'E_engineering_stage1':'All three >=98/100; Stage2 engineering target95/100; never lowered after learning.',
   'F_diagnostics':'Every selected policy has complete action, collision and progress accounting plus first success/failure trajectories; poor behavior is explicitly reported.',
   'outcomes':'Stage1 engineering pass -> PILOT ACCEPTED, learning sanity only; otherwise any selected policy >=66/100 -> PARTIALLY ACCEPTED; otherwise REJECTED learning failure. Resource/instrumentation blockers imply partial rather than an unearned positive claim. Full curriculum acceptance prohibited here.'},
 'early_stopping':['Nonfinite rewards/observations/losses/parameters or gradients stop immediately.',
   'After >=8192 collected transitions, stop a run if two validation windows both have zero success and stay>=98% or collision/action>=80%.',
   'Per run <=600 seconds including validation and <=2,000,000,000 peak process bytes; campaign learning/evaluation <=1800 seconds.',
   'Stop at each exact preregistered cap. Do not replace seeds, extend budgets, change rewards or thresholds after failure.'],
 'max_seconds_per_run':600,'max_campaign_seconds':1800,'max_peak_process_bytes':2000000000,
 'finite_horizon_handling':'Raw env keeps Gymnasium truncation. TrainingAdapter treats observed budget exhaustion as an absorbing finite mission boundary, preventing SB3 time-limit bootstrapping; Phi=0 at success and timeout for optional shaping.',
 'learn_segments':'Six stage1 learn calls of4096, constant LR/clip; reset_num_timesteps only first call. Validate after updates, not before last update. Stage2 ten segments if authorized by progression.',
 'bank_manifest':'scenarios/phase2_v1/manifest.json','bank_manifest_sha256':sha256(ROOT/'scenarios/phase2_v1/manifest.json'),
 'baselines_sha256':sha256(evidence/'baselines.json'),'campaign_directory':campaign,
 'source_hashes':{p.relative_to(ROOT).as_posix():source_hash(p) for p in sorted(sources)},
 'prohibitions':['final held-out rollouts','historical PPO in v2','A* fallback for PPO','world models','driving','LLM/VLA','automatic publication'],
 'sources':{'SB3':'https://stable-baselines3.readthedocs.io/en/v2.3.2/modules/ppo.html',
            'potential_shaping':'https://people.eecs.berkeley.edu/~pabbeel/cs287-fa09/readings/NgHaradaRussell-shaping-ICML1999.pdf'}}
path=report/'protocol_v1.json'
with path.open('x',encoding='utf-8') as stream:json.dump(protocol,stream,indent=2);stream.write('\n')
digest=sha256(path)
markdown=f'''# Phase 2 preregistered protocol v1

Frozen before any PPO training. SHA-256 of the exact machine-readable
`protocol_v1.json`: **{digest}**. Frozen UTC: {protocol['frozen_at_utc']}.
Phase 1 base: `{protocol['phase1_commit']}`. The JSON is authoritative for all
seeds, hashes, thresholds, hyperparameters and stopping rules. No learned result
was available when this document was written.

## Questions and hypotheses

Can PPO learn goal-directed navigation with observable task state within a bounded
CPU pilot, then transfer to a pickup/delivery task? Does it exceed trivial behavior
without a fallback? Reproduced observation aliasing is a correctness defect; its
causal contribution to the historical optimization failure remains unisolated.
Hypotheses and primary/secondary metrics are enumerated in the JSON.

## Scenarios and curriculum

Five stages: 4x4 navigation while initially carrying; 4x4 pickup/delivery; 6x6 static
wall/gap layouts; temporary blockages; three sequential tasks. Engineering success
thresholds remain 98%, 95%, 90%, 85%, 80%. A* reaches 100% on all five validation
banks, so no threshold reduction is justified by baseline infeasibility.

Each stage has 16 debugging, 100 validation, 24 final-ID and 24 shift definitions:
820 new serialized scenarios. Only debugging/validation may execute. Final banks
are defined/hash-checked only. The accepted original 64-scene bank is preserved.
Training procedurally samples a separate 100,000-seed namespace per stage; training
streams are seeded 101,202,303, vector ranks add0..3. Stage1 training/validation use
disjoint ordered start-goal pairs. Stage2 splits complete robot/pickup/dropoff triples
by hash. Stages3-5 separate horizontal/vertical layout families; this is a stronger
generalization challenge, not a claim of universal IID sampling. Empty Stage1/2 maps
necessarily overlap in topology; pair/triple separation does not eliminate all
compositional overlap. No per-role repeated content fingerprint is allowed.

## Information and reward

Accepted v2 Dict observations, equal public full information for all methods.
Stages1/2 have no obstacle schedules. Full dynamic stages expose future births;
no predictive-learning claim or privileged oracle comparison is made. Stage1's
explicit initial carrying state removes pickup discovery for a navigation sanity
check. H=40 for both early stages preserves identical network input shape; effective
Stage1 budget24 is observed. Reward v1 (-.1,-5,+1,+10) is the sole trained variant.
Potential Manhattan shaping is implemented/tested as a future experiment, not trained.

## Architecture, optimizer and terminal boundaries

SB3 2.3.2 MultiInputPolicy, flatten each Dict tensor; separate [64,64] tanh actor and
critic; orthogonal default initialization and Adam. Early-stage feature dimension305,
47,878 parameters; default Phase1 10x10 configuration has218,118. Input dimension
changes with the declared curriculum, not through a new neural architecture.
Four serial vector environments, n_steps128, batch64, ten epochs, LR.0003, gamma.99,
GAE.95, clip.2, entropy coefficient0, value coefficient.5, gradient norm.5, targetKL.03.
Short rollouts permit more updates within the pilot; targetKL bounds excessive updates.
Entropy0 retains the historical setting rather than mixing an exploration treatment.
Network/gradient/preprocessing diagnostics run before learning with no optimizer step.

The budget is part of the finite mission. Raw evaluation reports truncation; the
training adapter makes that boundary absorbing to prevent value bootstrap into a
nonexistent continuation. Optional shaping uses gammaPhi(next)-Phi(current), Phi=0
at both task success and finite timeout. It uses only public Manhattan mission
coordinates, no privileged shortest path. This terminal convention is explicit.

## Budgets, selection and progression

Stage1: 24,576 actual collected transitions per seed, three seeds, maximum73,728.
Stage2: at most40,960 additional per seed, only if **all three** Stage1 policies meet
98/100 validation success. Stage2 transfers same-seed selected weights/optimizer;
parent interactions remain included in the global budget. Maximum total196,608,
below the authorized200,000. Collection blocks512, validation every4096 after
updates and at initialization. Every segment uses a constant LR/clip. Actual counters
and conservative crash reservations are recorded in a cross-run ledger. No Stage3-5
PPO training is authorized by this protocol. No replacement runs or hidden extensions.

Select on validation success, completion, fewer collisions, fewer steps, then earliest
checkpoint. Initialization is excluded. Preserve all checkpoints and representative
first-two success/failure trajectories. No final test is executed. Per-policy Wilson
intervals are descriptive across scenarios; repeated selection and three seeds do not
support confirmatory superiority claims or a precise population training-seed interval.

## Stopping, failures and acceptance

Immediate numerical failure stops; resource caps600 seconds/run,1800 campaign seconds,
2GB peak process working set. After8192 steps, two consecutive zero-success windows
with >=98% stay or >=80% collision actions trigger early stop. Exact timestep cap
always stops. Meaningful learning gateD requires every seed >=80% success and at
least20 percentage points over random's46%; engineering gateE remains98% all seeds.
If Stage1 fails, stop progression and report diagnostics. Any seed reaching66% without
all meeting98% yields partial pilot acceptance; no seed reaching66% yields rejection.
Engineering pass supports **pilot learning sanity only**, never full curriculum.
All negative results and deviations are retained. Protocol changes require explicit
versioned deviations, never silent threshold/difficulty edits.

## Reproduction and sources

Python3.10.11, Windows CPU, Torch2.3.1+cpu, deterministic algorithms, one Torch thread;
no package upgrade/cloudGPU. The explicit training command needs this JSON, its exact
digest and the authorization token, plus committed reviewed source. Every checkpoint
records code commit, source/config/lock/model hashes, schema, curriculum, generator,
seed, actual interactions, parent, hardware, timing and selection criteria.
See [SB3 PPO documentation]({protocol['sources']['SB3']}) for the implementation
contract, and [Ng, Harada and Russell]({protocol['sources']['potential_shaping']})
for the potential-difference shaping construction under its MDP assumptions.
'''
with (report/'PHASE2_PREREGISTERED_PROTOCOL.md').open('x',encoding='utf-8') as stream:stream.write(markdown)
(report/'protocol_v1.sha256').write_text(digest+'  protocol_v1.json\n',encoding='utf-8')
print(json.dumps({'protocol_sha256':digest,'campaign':campaign,'training_performed':False},indent=2))
