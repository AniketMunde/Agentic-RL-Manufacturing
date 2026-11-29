"""Build descriptive reports/plots from completed pilot evidence, never train."""
from collections import Counter
import csv
import json
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import xml.etree.ElementTree as ET
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from src.rl.phase2.protocol import sha256
from src.rl.phase2.curriculum import STAGES
from src.scenarios import load_scenario

R=ROOT/'reports/rehabilitation_phase2';E=R/'evidence';P=R/'plots';P.mkdir(exist_ok=True)
protocol=json.loads((R/'protocol_v1.json').read_text())
C=ROOT/protocol['campaign_directory']
campaign=json.loads((C/'campaign_result.json').read_text())
runs=campaign['runs']
verification=json.loads((E/'postrun_verification.json').read_text())
baselines=json.loads((E/'baselines.json').read_text())
validation=[r for r in baselines['rows'] if r['role']=='validation']

def write(name,text):
    with (R/name).open('x',encoding='utf-8') as stream:stream.write(text.strip()+'\n')
def table(headers,rows):
    return '\n'.join(['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |']+
                     ['| '+' | '.join(str(c) for c in row)+' |' for row in rows])
def percent(value):return f'{100*value:.1f}%'
def f(value):return 'n/a' if value is None else f'{value:.3f}'
def csv_file(name,rows):
    with (E/name).open('x',encoding='utf-8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)

selected=[]
for run in runs:
    a=run['selected_validation']
    selected.append({'training_seed':run['training_seed'],'actual_collected':run['actual_collected'],
        'selected_at_collected':run['selected_at_collected'],**{k:a[k] for k in ['success_rate','completion_rate',
        'mean_collisions','mean_steps_all','timeout_rate','stay_fraction','path_efficiency_success_only','mean_inference_ms']},
        'checkpoint':run['selected_checkpoint'],'sha256':run['selected_sha256']})
csv_file('selected_policy_metrics.csv',selected)
csv_file('baseline_validation_metrics.csv',[{k:r[k] for k in ['stage','controller','success_rate','completion_rate',
    'mean_reward_v1','mean_collisions','mean_steps_all','timeout_rate','stay_fraction','mean_inference_ms']} for r in validation])
curves=[{'training_seed':r['training_seed'],'collected':e['collected'],**{k:e['evaluation'][k] for k in
    ['success_rate','completion_rate','mean_reward_v1','mean_collisions','mean_steps_all','stay_fraction']}} for r in runs for e in r['evaluations']]
csv_file('validation_curves.csv',curves)

plt.rcParams.update({'font.size':10,'figure.dpi':140})
for key,label,name in [('success_rate','Validation success (%)','success'),
                       ('completion_rate','Delivery completion (%)','completion'),
                       ('mean_collisions','Collision attempts / episode','collisions'),
                       ('mean_reward_v1','Mean external reward v1 / episode','reward')]:
    fig,ax=plt.subplots(figsize=(7.5,4))
    scale=100 if key in {'success_rate','completion_rate'} else 1
    for run in runs:
        ax.plot([e['collected'] for e in run['evaluations']],
                [scale*e['evaluation'][key] for e in run['evaluations']],marker='o',label=f'Seed {run["training_seed"]}')
    if key in {'success_rate','completion_rate'}:
        ax.axhline(98,color='black',ls='--',lw=1,label='Preregistered threshold 98%')
        ax.axhline(46,color='gray',ls=':',lw=1,label='Random validation 46%')
        ax.set_ylim(-2,104)
    ax.set(xlabel='Collected training environment transitions',ylabel=label,title='Stage 1: fixed 100-mission validation bank')
    ax.grid(alpha=.2);ax.legend(fontsize=8);fig.tight_layout();fig.savefig(P/f'{name}.png');plt.close(fig)

keys=[('train/entropy_loss','Policy entropy (negative entropy loss)',-1),
      ('train/value_loss','Value loss',1),('train/policy_gradient_loss','Policy gradient loss',1),
      ('train/approx_kl','Approximate KL',1),('train/clip_fraction','Clip fraction',1),
      ('train/explained_variance','Explained variance',1)]
fig,axes=plt.subplots(3,2,figsize=(11,9))
for ax,(key,label,sign) in zip(axes.flat,keys):
    for run in runs:
        logs=[json.loads(line) for line in (ROOT/run['directory']/'optimization.jsonl').read_text().splitlines()]
        logs=[v for v in logs if key in v and v[key] is not None]
        ax.plot([v['global_timestep'] for v in logs],[sign*v[key] for v in logs],label=f'Seed {run["training_seed"]}',lw=1)
    ax.set(xlabel='Collected transitions',ylabel=label);ax.grid(alpha=.2)
axes[0,0].legend(fontsize=8)
fig.suptitle('PPO optimizer diagnostics — separate units on separate axes')
fig.tight_layout();fig.savefig(P/'training_diagnostics.png');plt.close(fig)

fig,ax=plt.subplots(figsize=(7.5,4))
for run in runs:
    episodes=json.loads((ROOT/run['directory']/'episodes.json').read_text())
    points=[]
    for upper in range(4096,24577,4096):
        batch=[e for e in episodes if upper-4096<e['global_timestep']<=upper]
        points.append(sum(e['success'] for e in batch)/len(batch) if batch else np.nan)
    ax.plot(range(4096,24577,4096),100*np.array(points),marker='o',label=f'Seed {run["training_seed"]}')
ax.set(xlabel='Collected transitions',ylabel='Training episode success (%)',title='All vector slots; non-overlapping 4,096-transition windows')
ax.legend();ax.grid(alpha=.2);fig.tight_layout();fig.savefig(P/'training_episode_success.png');plt.close(fig)

failed_run=runs[-1]
failure_payload=json.loads((ROOT/failed_run['directory']/f'validation_{failed_run["selected_at_collected"]:06d}.json').read_text())
failed=[row for row in failure_payload['episodes'] if not row['success']]
failure_details=[]
for row in failed:
    sc=load_scenario(ROOT/f'scenarios/phase2_v1/stage1/validation/{row["scenario_seed"]}.json')
    failure_details.append({'scenario_id':row['scenario_id'],'robot':list(sc.initial_robot),
        'goal':list(sc.tasks[0].dropoff),'steps':row['steps'],'collisions':row['collisions'],
        'stay_fraction':row['stay_fraction'],'oscillation_fraction':row['oscillation_fraction']})
with (E/'failure_details.json').open('x',encoding='utf-8') as stream:json.dump(failure_details,stream,indent=2)
fig,axes=plt.subplots(1,2,figsize=(8,4))
examples=[r['result'] for r in failure_payload['representative_trajectories'] if r['category']=='failure']
for ax,result in zip(axes,examples):
    positions=[result['trajectory'][0]['state_before']['robot_pos']]+[s['state_after']['robot_pos'] for s in result['trajectory']]
    xy=np.array(positions)
    ax.plot(xy[:,1],xy[:,0],'-o',ms=4,label='Executed path (repeated cycles overlap)')
    goal=result['final_state']['tasks'][0]['dropoff']
    ax.scatter(goal[1],goal[0],marker='*',s=150,label='Delivery goal')
    ax.scatter(xy[0,1],xy[0,0],marker='s',s=80,label='Start')
    ax.set(xlim=(-.5,3.5),ylim=(3.5,-.5),xticks=range(4),yticks=range(4),xlabel='Column',ylabel='Row',
           title=result['scenario_id'].split('-')[-1])
    ax.grid(alpha=.3);ax.set_aspect('equal')
axes[0].legend(fontsize=7,loc='upper left');fig.suptitle('Seed 303: first two validation failures, 24-step timeouts')
fig.tight_layout();fig.savefig(P/'representative_failures.png');plt.close(fig)

baseline_table=table(['Stage','Controller','Success','Completion','Mean reward v1','Collisions/episode','Steps/episode','Timeout'],
    [[r['stage'],r['controller'],percent(r['success_rate']),percent(r['completion_rate']),f(r['mean_reward_v1']),
      f(r['mean_collisions']),f(r['mean_steps_all']),percent(r['timeout_rate'])] for r in validation])
write('BASELINE_EVALUATION_REPORT.md',f'''# Baseline evaluation report

{baseline_table}

Each row uses the same 100 validation scenarios within its stage. Separate debugging
evaluations use16 scenarios/stage and are retained in `evidence/baselines.json`.
Total baseline episodes:2,320 across five stages, two roles and four controllers.
Baseline wall time:{baselines['wall_seconds']:.2f}s. Complete trajectories for the first
two successes/failures and per-scenario cost/provenance metrics are in the unique
campaign directory `{protocol['campaign_directory']}`. Random uses one fixed independent
action stream per scenario; its46% Stage1 score is not an exact expectation over
all possible random policies. A pre-freeze run accidentally rewound its generator on
recovery; it is retained only as superseded evidence, not used in this table.

Always-stay calibrates no progress. Greedy chooses the minimum Manhattan successor
with fixed action-order tie breaking and no obstacle search; repeated collisions on
walls are counted to the finite horizon. A* uses only the same public v2 observation,
replanning from actual state. No oracle is needed for this full-information comparison;
none was implemented or mislabeled. All receive identical scenarios, budgets and
event schedules. Future schedules are public in dynamic full mode; this is a
known-schedule benchmark, not a predictive-learning result.

The canonical runner records bounded same-mission recovery with no controller
switching. PPO recovery reset is a no-op, so it does not rescue its behavior. A*
can explicitly wait through a known temporary block; those actions/costs are counted.
All controllers execute through RolloutRunner. No final-ID or shift scenario is run.
''')

write('CURRICULUM_DESIGN.md',f'''# Curriculum design and actual progression

{table(['Stage','Grid','Tasks','Nominal/effective budget','Success threshold','Actual PPO status'],
 [[s.number,f'{s.grid}x{s.grid}',s.tasks,f'{s.horizon}/{s.execution_budget}',percent(s.threshold),
   'Attempted: all3 learned;2/3 meet engineering threshold' if s.number==1 else 'Not trained'] for s in STAGES.values()])}

Stage1 starts with the task already picked, at its pickup coordinate; the sole
learning objective is delivery navigation. No pickup reward is inserted. Stage2
would start pending and learn pickup then delivery. Identical H40/task-count/grid
keeps these two input contracts and neural architecture compatible. A Stage2 run
would warm-start same-seed selected Stage1 weights and optimizer, record its parent
and charge all parent/new transitions. This branch was not executed because one
Stage1 seed missed98%. Later stages are implemented and baseline-validated only.

The bank contains820 records:500 validation,80 debugging,120 final-ID and120 shift.
Final definitions are hash-checked but forbidden by the Phase2 execution guards.
The old64-scene bank is unchanged. Training seed namespaces and ordered-pair/triple
separation are in the frozen protocol. Stage3-5 training uses horizontal walls and
validation uses vertical walls; a layout family shift is explicit. Empty maps share
topology by design. No family-independent robotics generalization is established.

Shift definitions use larger grids. Their observation shapes therefore differ from
the fixed flattened policy: **they are definitions, not a claim that this checkpoint
can be evaluated on them unchanged**. Before any later shift benchmark, define a
separately versioned shape-compatible shift or explicitly justified policy interface;
do not silently alter this frozen bank. No held-out result was inspected.
''')

optimization=[]
for run in runs:
    d=json.loads((ROOT/run['directory']/'diagnostics_024576.json').read_text())
    optimization.append([run['training_seed'],f(d['last_optimization']['train/entropy_loss']*-1),
        f(d['last_optimization']['train/value_loss']),f(d['last_optimization']['train/policy_gradient_loss']),
        f(d['last_optimization']['train/approx_kl']),f(d['last_optimization']['train/clip_fraction']),
        f(d['last_optimization']['train/explained_variance']),percent(d['stay_fraction']),d['collisions']])
write('PPO_TRAINING_DIAGNOSTICS.md',f'''# PPO training diagnostics

{table(['Seed','Final entropy','Value loss','Policy-gradient loss','Approx KL','Clip fraction','Explained variance','Training stay fraction','Training collisions'],optimization)}

These are actual SB3 optimizer measurements at the final update and cumulative
training action counts. They are not validation metrics or proof of policy quality.
Both branches have finite nonzero backward gradients; hooks reject nonfinite
gradients during all updates. No nonfinite reward, observation, parameter or loss
was reported. An undefined explained variance would be logged as null, never zero.
TargetKL may shorten optimization epochs; collected transitions remain unchanged.
Raw optimizer JSONL and all-slot episode JSON are retained per run.

The model uses305 flattened public features and47,878 parameters: grid128,
schedule160 (all zero in these empty static stages), tasks9 and context8. Per-key
extractors are Flatten; float32 inputs are not image-normalized into a CNN.
Actor/critic each have two64-unit tanh layers, with SB3 default orthogonal initialization.
Each initial action distribution has five finite normalized probabilities; inspection
performs backward only, without an optimizer step. Phase1's larger default input
has218,118 parameters; the architecture rule remains unchanged.

All three seeds ran24,576 transitions, in six4096-transition learning segments,
four vector slots and512-transition PPO rollouts. Constant LR/clip avoids a hidden
annealing change between segments. Validation happens after updates. Training
terminates only at the registered cap in these runs; no numerical/resource early
stop occurred. Episode totals include every vector slot, including asynchronous ends.

Stage1 has no pickup discovery because initialization is already carrying. Delivery
success is measured directly; zero pickup-event counts are expected here. This
does not validate learning a manufacturing pickup sequence or dynamic navigation.

![Validation success](plots/success.png)
![All-slot training success](plots/training_episode_success.png)
![Optimizer diagnostics](plots/training_diagnostics.png)
''')

metrics_table=table(['Training seed','Selected at','Validation success','Completion','Collisions/episode','Steps all','Timeout','Stay','Path efficiency (success only)'],
    [[r['training_seed'],r['selected_at_collected'],percent(r['selected_validation']['success_rate']),
      percent(r['selected_validation']['completion_rate']),f(r['selected_validation']['mean_collisions']),
      f(r['selected_validation']['mean_steps_all']),percent(r['selected_validation']['timeout_rate']),
      percent(r['selected_validation']['stay_fraction']),f(r['selected_validation']['path_efficiency_success_only'])] for r in runs])
seed_rates=[r['selected_validation']['success_rate'] for r in runs]
write('PPO_VALIDATION_RESULTS.md',f'''# PPO validation results

{metrics_table}

All selected PPO episodes report requested/effective controller=ppo, checkpoint hash
and fallback=false. Each policy evaluated the same100 validation scenarios as the
baselines. Checkpoint reload reproduced every task/action/cost outcome for all100
episodes of each seed; timing fields naturally vary. Debugging success after fixed
selection:101=16/16,202=16/16,303=14/16. Debugging did not select checkpoints.

Across three independent training seeds: mean selected validation success
{percent(statistics.mean(seed_rates))}, sample standard deviation
{100*statistics.stdev(seed_rates):.2f} percentage points, range90-100%. These policies
reuse the same100 scenarios;290/300 is not300 independent scenarios. Per-policy
Wilson95% scenario intervals are96.30-100% for each100/100 policy and82.56-94.48%
for90/100. They are descriptive conditional-on-policy intervals, optimistic after
repeated checkpoint selection; no reliable population training-seed interval or
statistical superiority claim follows from three seeds.

Paired Stage1 baselines:random46%,stay0%,greedy100%,A*100%. Selected PPO differences
from random are+54,+54,+44 percentage points. Two seeds match the shortest-path
baseline on this bank; the third loses ten missions. Successful-only average length
for seed303 is computed on an easier successful subset and must not be called more
efficient than an all-success controller. Static path efficiency equals1 on its
successes while the ten failures cost24 steps each.

Selection used validation only:success,completion,fewer collisions,fewer all-episode
steps,earliest checkpoint. All21 checkpoints, including three ineligible initial
models, remain in unique run directories. No hidden A* fallback, held-out evaluation,
reward tuning or threshold change occurred. No Stage2-5 PPO comparison exists.

![Collision attempts](plots/collisions.png)
![Delivery completion](plots/completion.png)
![External reward](plots/reward.png)

Completion equals success in this single-delivery stage; the separate plot is supplied
for the requested metric, not presented as independent evidence. Native learned
inference averaged about0.30ms in this small CPU run. This is an instrumented software
measurement, not a deployment/hardware latency guarantee.
''')

failure_table=table(['Scenario seed','Start','Goal','Steps','Collisions','Stay','Two-step oscillation fraction'],
    [[r['scenario_id'].split('-')[-1],r['robot'],r['goal'],r['steps'],r['collisions'],
      percent(r['stay_fraction']),f(r['oscillation_fraction'])] for r in failure_details])
write('POLICY_FAILURE_ANALYSIS.md',f'''# Policy failure analysis

Seed303 selected at16,384 transitions fails10/100 validation missions, all by the
24-step finite budget. It uses no stay actions and no collision attempts on this
selected bank. Zero collisions therefore does not establish reliable task completion.
Its mean two-step oscillation fraction across episodes is8.83%.

{failure_table}

The first two failed trajectories are selected by fixed scenario order, not visual
preference. Scenario1300009 starts(0,3),goal(3,3), then cycles between(2,1) and(2,2).
Scenario1300020 starts(1,0),goal(3,3), then cycles between(1,2) and(2,2). Every action,
state, reward and boundary remains in the referenced validation JSON. All other
failure rows are retained, so the illustrations cannot hide their frequency.

![First two failures](plots/representative_failures.png)

The current deterministic recovery recognizes collisions and unchanged positions,
not movement oscillation; these cycles produce no recovery decision. Adding a
fallback would mask the pure-policy result, so none is allowed. The final-stage
validation curve for seed303 plateaus around88-90% despite improving value statistics.
Lower loss or reward alone is insufficient for the98% engineering target.

Meaningful goal-directed learning is experimentally established in this simpler v2
setting:all seeds improve substantially over their initial policies and random
baseline, and successful paths are shortest. Generalized pickup, obstacles, dynamics,
multiple tasks and uncertain observations remain untrained. Insufficient budget,
representation bias, deterministic action ties and exploration are hypotheses;
no controlled ablation isolates their contributions. Correct observation alone is
not proven sufficient to meet a robust across-seed target.
''')

resources=table(['Seed','Collected','Training wall(s)','Training CPU(s)','Run wall incl.validation(s)','Process peak(MiB)','Transitions/training second'],
    [[r['training_seed'],r['actual_collected'],f(r['training_wall_seconds']),f(r['training_cpu_seconds']),
      f(r['total_run_wall_seconds']),f(r['peak_process_bytes']/1024**2),
      f(r['actual_collected']/r['training_wall_seconds'])] for r in runs])
write('COMPUTATIONAL_RESOURCE_REPORT.md',f'''# Computational resource report

{resources}

Actual learning interactions:73,728 total, not the nominal25,000 rounded upward.
Every seed uses24,576=48 complete512-transition rollouts. No resumed historical
training or unrecorded learning run occurred. Stage2 allocation122,880 remained
unused;196,608 was a conditional maximum, never a claimed actual expenditure.
The global authorization ceiling200,000 was respected and this protocol is closed.

Measured campaign wall:{campaign['wall_seconds']:.3f}s, including construction,
validation and saving. Pure learning wall:{sum(r['training_wall_seconds'] for r in runs):.3f}s;
learning CPU:{sum(r['training_cpu_seconds'] for r in runs):.3f}s. Corrected baseline
wall:{baselines['wall_seconds']:.3f}s. Test, preparation, report and interactive-browser
time are separate and not included in campaign timing. The superseded pre-freeze
baseline consumed additional evaluation-only compute, no learning transitions.

Peak Windows process working set:{max(r['peak_process_bytes'] for r in runs)/1024**2:.2f}MiB.
This is a cumulative process high-water mark, not independently reset per seed; do
not sum the three peaks. Limits600s/run,1800s/campaign and2GB were not approached.
Torch CPU, one compute/inter-op thread, deterministic algorithms, supported existing
Python3.10.11/Torch2.3.1+cpu stack. No GPU, cloud service, package installation or
upgrade was used. The dependency lock hash is
`{sha256(ROOT/'requirements.lock.txt')}`. Checkpoint manifests record OS/hardware.

No full five-stage training cost has been measured. Extrapolation from this tiny
empty-grid case to dynamic6x6 tasks would be speculative. The bounded result supports
ordinary-laptop feasibility for this pilot only.
''')

suite=ET.parse(E/'final_tests.xml').getroot().find('testsuite')
write('PHASE2_REGRESSION_REPORT.md',f'''# Phase 2 regression report

Phase1 reverification:103 passed,0 failures/skips,19 warnings. Initial focused new
suite:24 passed,3 failed. Those failures exposed Windows unlink-while-open in the
budget lock and missing64-bit ctypes handle signatures for resource measurement.
Both were fixed before protocol freeze or PPO training; no tests were weakened.

Full pretraining suite:130 passed,0 failures/errors/skips,19 warnings. Full postrun
suite: **{suite.attrib['tests']} passed, {suite.attrib['failures']} failures,
{suite.attrib['errors']} errors, {suite.attrib['skipped']} skipped**,19 warnings,
JUnit runtime{float(suite.attrib['time']):.3f}s. JUnit XML files are under evidence.
The27 new cases include parameterized cases and extend the existing103; no arbitrary
coverage percentage is claimed.

New behavior validated:five curriculum configurations, typed observation bounds and
initial carrying, pair/triple/layout-family separation,820 bank hashes/duplicate keys,
held-out role rejection, RNG continuity through recovery, potential shaping and
discounted telescoping, timeout absorption/no SB3 bootstrap, external reward accounting,
actual baseline behavior/provenance, conservative budget reservations/duplicates/caps,
stage progression/authorization guards, actual untrained checkpoint save/load and
curriculum compatibility,305-feature/47,878-parameter preprocessing/backward gradients,
all-vector diagnostics, nonfinite logging and checkpoint selection tie breaking.
The default training command still refuses to train; tests themselves forbid PPO.learn.

Additional postrun acceptance checks verified21 actual checkpoint hashes/manifests,
exact selected-policy reload replay on100 validation scenarios each,328 Phase1
protected hashes,203 original live hashes and the historical archive. These are
artifact/integration checks, not extra pytest case-count inflation.

Browser validation used real local Streamlit in native Chrome because the browser
access host was unavailable. The displayed mission StorageA(1,1)->AssemblyB(8,8)
completed16 steps,reward9.4,zero collisions,one delivery,effective A*,fallback=false,
termination=success. Grid, task/action tables and result were visually observed.
The created tab and temporary server were closed. This is an actual browser check;
headless AppTest coverage is separately retained. It did not display a trained PPO
policy or validate dynamic-PPO navigation. Existing warning categories remain visible.
''')

gates={'A':('Phase1 preservation','PASS'),'B':('Regression correctness','PASS'),
       'C':('Experiment reproducibility','PASS'),'D':('Meaningful Stage1 learning >=80% all seeds','PASS'),
       'E':('Preregistered Stage1 engineering success >=98% all seeds','FAIL'),
       'F':('Behavioral diagnostics and failure visibility','PASS'),'G':('Scientific integrity','PASS'),
       'H':('CPU/resource compliance','PASS'),'I':('Honest reporting','PASS')}
outcome='PHASE 2 PILOT PARTIALLY ACCEPTED — FURTHER DIAGNOSTICS REQUIRED'
with (E/'acceptance_gates.json').open('x',encoding='utf-8') as stream:
    json.dump({'outcome':outcome,'gates':{k:{'criterion':v[0],'status':v[1]} for k,v in gates.items()},
        'learning_sanity_established':True,'engineering_stage1_passed_all_seeds':False,
        'full_curriculum_accepted':False,'actual_collected':73728},stream,indent=2)
write('PHASE2_ACCEPTANCE_REPORT.md',f'''# {outcome}

PPO learned useful single-goal navigation, but the across-seed98% engineering
criterion failed. Selected validation success:100%,100%,90%; actual73,728 collected
transitions. **Stage2 did not run. Stages3-5 were baseline-validated, not PPO-trained.**

{table(['Gate','Criterion','Status'],[[k,*v] for k,v in gates.items()])}

Engineering infrastructure passes its preservation/reproducibility/regression checks.
Pilot learning sanity passes the frozen80%-and-random-margin criterion. Robust
Stage1 policy-quality acceptance and full curriculum acceptance do not pass. Two
seeds individually meet98%; that cannot substitute for the all-three rule.

{metrics_table}

The selected policies have no fallback. All21 model hashes match manifests; loading
the three selected files reproduces all300 task/action/cost outcomes. No final-ID,
shift or original held-out scenario was executed. The protocol/hash is unchanged.
Reward v1 was the only trained variant; optional shaping was tested arithmetically.
Historical203 live artifact/audit hashes and328 Phase1 protected hashes pass.
No historical checkpoint/result/report was changed. Python3.10 CPU dependencies
were retained without installation. The final suite passes130 tests,19 warnings.
Native Chrome dashboard mission validation also passes; it is not PPO UI validation.

Phase1 was committed locally at3231d36 with byte-preservation correction7647441;
both commits retain history. Phase2 training source is commit e8f4058 on
rehabilitation/phase2. A failed staged-byte check did not stop the first command
sequence; the additional correction commit and verified hashes are recorded in the journal.
No GitHub push or history rewrite occurred. Raw models/logs/trajectories stay in
unique ignored run directories; compact manifests/metrics/hashes and reports are
reviewable in this directory. `evidence/artifact_index.json` inventories the outputs.

Remaining blockers:seed303's10 collision-free oscillatory timeouts; no trained
pickup/delivery, obstacle/dynamic or multi-task stage; only three training seeds;
repeated validation selection and empty-layout compositional overlap; fixed-shape
models cannot directly consume the larger-grid shift definitions. No fresh-machine
install or real robot/driving/safety validation was performed. No causal ablation
establishes why the historical policy failed or which single correction enabled
the current simpler learning result.

Recommended next step:review the seed303 failed trajectories, then preregister one
matched-seed Stage1 intervention (potential-based Manhattan shaping or entropy bonus,
separately) under a new explicit protocol. Do not spend the unused budget or advance
the curriculum automatically. Phase3 is proposed only, not implemented.
''')

write('PHASE3_SCIENTIFIC_BENCHMARK_PROPOSAL.md','''# Phase 3 scientific benchmark proposal — not executed

Phase3 is premature until all-seed Stage1 quality and a bounded pickup/delivery pilot
pass. The next actual development step should remain Phase2 diagnostics: inspect
seed303's oscillation on the fixed validation bank, then preregister one controlled
intervention. Compare reward_v1 with potential_manhattan_v1 at the same seeds,
24,576 collected transitions/run, unchanged observations/architecture and external
metrics. Three additional shaped runs would consume73,728 transitions; the combined
reference-plus-intervention total147,456 would fit below200,000, but the current
protocol is closed after its progression failure. New explicit approval/protocol
is required; no unused allocation is silently spent. An entropy-bonus experiment
is an alternative, not a simultaneous extra change.

If Stage1 meets98% across seeds, use a separately bounded same-seed transfer study
for pickup/delivery, counting parent training interactions. Only then authorize
static-layout, temporary-block and multi-task stages. Avoid architecture growth
unless action/feature/gradient evidence supports a specific hypothesis. Test a
small relative-coordinate feature intervention separately if representation bias
remains plausible; do not claim it proven from oscillation alone.

A later confirmatory benchmark should freeze a selected policy/reward/protocol,
replicate at least five training seeds if feasible, and use100-200 validation scenes
per matched layout family plus independently frozen final-ID and shift banks.
Keep task/layout families grouped and audit content fingerprints, not just seeds.
Define shifts compatible with the selected policy's input shape or explicitly
design/authorize a variable-shape interface before results. Preserve the present
larger-grid definitions as an archived design, rather than silently changing them.

Primary endpoints:delivery success and completion. Secondary endpoints:collision
exposure, finite failures, all-episode steps, static/dynamic efficiency, recovery
frequency, action/stay/oscillation behavior, latency and training/execution cost.
Compare random, stay, greedy and A* with equal observations, schedules and budgets.
Use matched scenario differences, training-seed dispersion and scenario clustering;
avoid treating repeated evaluations as independent data. Report all failed seeds
and any budget/timeouts. Choose checkpoints on validation only, then authorize a
single final held-out evaluation. No final evaluation is part of this proposal.

World models, autonomous driving, LLM/VLA integration and publication are outside
this proposal's implementation scope. No production or automotive safety conclusion
follows from a toy grid-navigation pilot.
''')

with (E/'browser_validation.json').open('x',encoding='utf-8') as stream:
    json.dump({'workflow':'Native Chrome UI via CUA; browser access host unavailable',
      'url':'http://127.0.0.1:8502','actual_browser':True,'command':'Move item A from Storage A to Assembly B',
      'pickup':[1,1],'dropoff':[8,8],'steps':16,'reward':9.4,'collisions':0,'deliveries':1,
      'requested_controller':'astar','effective_controller':'astar','fallback':False,'termination':'success',
      'visually_observed':['grid','mission','task/action tables','final metrics'],
      'screenshot':'Viewed directly in tool session; no screenshot file claimed',
      'cleanup':'Created tab closed; temporary server PID26012 stopped',
      'limits':['No trained PPO dashboard integration test','No exhaustive visual layout audit']},stream,indent=2)

artifacts=[]
for path in sorted(C.rglob('*')):
    if path.is_file():
        artifacts.append({'path':path.relative_to(ROOT).as_posix(),'bytes':path.stat().st_size,'sha256':sha256(path)})
with (E/'artifact_index.json').open('x',encoding='utf-8') as stream:
    json.dump({'campaign':protocol['campaign_directory'],'files':artifacts,
               'raw_outputs_git_ignored':True,'superseded_pre_freeze_campaign':'runs/phase2/pilot_6dbd83f3a0c74144b97266eb2c89ff8f',
               'held_out_rollouts':0},stream,indent=2)
with (R/'PHASE2_IMPLEMENTATION_JOURNAL.md').open('a',encoding='utf-8') as stream:
    stream.write('''\n## Completed learning and acceptance\n\n- Training source commit e8f4058, frozen protocol unchanged. Three Stage1 runs collected exactly24,576 transitions each:73,728 total. No early numerical/resource stop. Selected validation success100%,100%,90%; checkpoint steps16,384/12,288/16,384. Stage2 was correctly skipped, no Stage3-5 training or final bank rollout.\n- Selected seed303 shows collision-free movement oscillation and ten timeouts. Preserved every checkpoint/window and first-two fixed-order success/failure trajectories; no fallback or positive-only selection. Reward_v1 only; shaping arithmetic tested but untrained.\n- Verified21 checkpoint hashes/manifests, exact reloaded outcomes for all100 validation scenarios/policy, and selected debugging results16/16,16/16,14/16.\n- Postrun full suite:130 passed,19 warnings,zero failures/errors/skips. All328 Phase1 protected files and203 original live artifact/audit hashes unchanged; historical archive hash matches.\n- Native Chrome visual/functional dashboard run completed the displayed grounded mission in16 steps,reward9.4,zero collisions with actual A*. Browser-host plugin unavailable, so native controls used; off-screen AX actions were recovered using observed screenshot coordinates. Created tab closed, temporary Streamlit process stopped after an escalated process query. No trained PPO dashboard behavior claimed.\n- Wrote all13 requested reports and separate metric/optimizer/failure plots, plus CSV/JSON evidence and raw-output hash index. Outcome:PHASE2 PILOT PARTIALLY ACCEPTED — FURTHER DIAGNOSTICS REQUIRED. GateE fails; no threshold/difficulty/protocol alteration or budget extension.\n''')
print(json.dumps({'outcome':outcome,'reports_created':9,'plots':len(list(P.glob('*.png'))),
                  'raw_artifacts_indexed':len(artifacts),'seed_mean_success':statistics.mean(seed_rates)},indent=2))
