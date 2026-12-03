"""Compact saved-evidence comparison and permitted post-selection diagnostics."""
import csv
import json
import time
import xml.etree.ElementTree as ET
from collections import Counter
import numpy as np
import torch
from stable_baselines3 import PPO
from . import study as s
from ...utils.path_planning import astar_path


def all_seed_gate(rows,kind):
    return len(rows)==3 and sorted(r['seed'] for r in rows)==list(s.SEEDS) and all(
        set(r['models'][kind]['families'])=={'id','cross'} and s.passes({f:{'aggregate':v} for f,v in r['models'][kind]['families'].items()}) for r in rows)


def cached_evaluation(path,model,scenarios,kind,h,stochastic=False):
    if path.exists():return s.read(path)
    value=s.evaluate(model,scenarios,kind,h,stochastic)
    s.exclusive(path,value);return value


def teacher_diagnostics(model,packed):
    indices=np.flatnonzero(packed['split']==1);obs={k:packed['obs_'+k][indices] for k in s.KEYS}
    predicted,_=model.predict(obs,deterministic=True);optimal=invalid=ties=0
    for i,action in zip(indices,predicted):
        grid=packed['obs_grid'][i];robot=tuple(np.argwhere(grid[:,:,3]>.5)[0]);goal=tuple(np.argwhere(grid[:,:,6]>.5)[0])
        walls=set(map(tuple,np.argwhere(grid[:,:,0]>.5)));delta=((-1,0),(1,0),(0,-1),(0,1),(0,0))[int(action)]
        target=tuple(a+b for a,b in zip(robot,delta));distance=len(astar_path((6,6),robot,goal,walls,set()))
        choices=[]
        for a,b in ((-1,0),(1,0),(0,-1),(0,1)):
            cell=(robot[0]+a,robot[1]+b)
            if not (0<=cell[0]<6 and 0<=cell[1]<6) or cell in walls:continue
            if len(astar_path((6,6),cell,goal,walls,set()))==distance-1:choices.append(cell)
        optimal+=int(target in choices);ties+=int(len(choices)>1)
        invalid+=int(not(0<=target[0]<6 and 0<=target[1]<6) or target in walls)
    return {'holdout_examples':len(indices),'exact_expert_action_accuracy':float(np.mean(predicted==packed['action'][indices])),
        'shortest_path_action_accuracy':optimal/len(indices),'invalid_action_fraction_on_expert_states':invalid/len(indices),
        'multiple_optimal_action_fraction':ties/len(indices),'scope':'Teacher-forced training-family holdout only; no environment transitions; optimal-path ties are not contradictory labels'}


def finish_results():
    p,digest=s.protocol();state=s.read(s.OUT/'state.json');rows=state['runs'];meta=s.read(s.OUT/'dataset.json')
    if not(len(rows)==3 and all(r['status']=='completed' and r['actual_ppo']==s.PPO_CAP for r in rows)):raise PermissionError('All three bounded runs must complete')
    if (s.OUT/'metrics.json').exists():raise FileExistsError('Final comparison already completed; reuse saved evidence')
    probes={label:[s.make_scenario(3,'training',r['index']) for r in meta['episodes'] if r['split']==split][:100] for split,label in ((0,'fit'),(1,'holdout'))}
    comparisons=[];diagnostics=[]
    for row in rows:
        directory=s.ROOT/row['directory']
        for kind,entry in row['models'].items():
            model=PPO.load(s.ROOT/entry['checkpoint'],device='cpu')
            if s.sha256(s.ROOT/entry['checkpoint'])!=entry['sha256']:raise PermissionError('Selected model changed')
            if kind=='behavior_cloning':
                with np.load(s.ROOT/meta['file'],allow_pickle=False) as packed:teacher=teacher_diagnostics(model,packed)
            else:teacher=None
            probe_results={label:cached_evaluation(directory/f'probe_{kind}_{label}.json',model,scenarios,kind,entry['sha256'])['aggregate'] for label,scenarios in probes.items()}
            stochastic={f:cached_evaluation(directory/f'stochastic_{kind}_{f}.json',model,s.load_family(f),kind,entry['sha256'],True)['aggregate'] for f in ('id','cross')}
            diagnostics.append({'method':kind,'seed':row['seed'],'training_family_closed_loop':probe_results,'teacher_forced':teacher,'stochastic_development':stochastic,
                'holdout_scope':'Scenario-disjoint BC early stopping; original PPO reset generator may subsequently revisit finite-support holdout cases. Fit probes use expert demonstration missions.'})
            for f,m in entry['families'].items():comparisons.append({'method':kind,'seed':row['seed'],'family':f,**m})
            s.emit(phase='selected_diagnostics',seed=row['seed'],method=kind,training_fit_success=probe_results['fit']['success_rate'],training_holdout_success=probe_results['holdout']['success_rate'])
    # Historical comparisons reuse exact frozen banks and canonical metrics, no repeated old study.
    old=s.read(s.OLD/'EXPERIMENT_REGISTRY.json')['runs']
    for arm,name in [('A','historical_ppo_matched_mlp'),('B','historical_ppo_goal_relative')]:
        for row in old:
            if row['arm']==arm:
                for f,m in row['selected_families'].items():
                    if f in ('id','cross'):comparisons.append({'method':name,'seed':row['training_seed'],'family':f,**m})
    diagnosis=s.read(s.OUT/'diagnosis.json');best=diagnosis['best_balanced_checkpoint'];model=PPO.load(s.ROOT/best['selected_checkpoint'],device='cpu')
    direct={k:cached_evaluation(s.RAW/f'historical_training_probe_{k}.json',model,v,'historical_ppo_goal_relative',best['selected_sha256'])['aggregate'] for k,v in probes.items()}
    diagnosis['same_selected_historical_policy_training_probes']=direct;s.atomic(s.OUT/'diagnosis.json',diagnosis)
    # Locate the already verified Phase2D new-ID baseline manifest by its frozen ledger path.
    new_id=s.read(s.OLD/'evidence/new_ID_baselines.json')
    cross=s.read(s.ROOT/'reports/rehabilitation_phase2/evidence/baselines.json')
    for family,group in [('id',new_id['rows']),('cross',[v for v in cross['rows'] if v['stage']==3 and v['role']=='validation'])]:
        for m in group:
            if m['controller'] not in ('random','greedy','astar'):continue
            comparisons.append({'method':m['controller'],'seed':'classical','family':family,**m})
    gates={kind:all_seed_gate(rows,kind) for kind in ('behavior_cloning','expert_initialized_ppo')}
    summaries=[]
    for kind in sorted({v['method'] for v in comparisons}):
        for family in ('id','cross'):
            values=[v for v in comparisons if v['method']==kind and v['family']==family];success=[v['success_rate'] for v in values]
            summaries.append({'method':kind,'family':family,'replicates':len(values),'mean_success':float(np.mean(success)),
                'sample_std_success':float(np.std(success,ddof=1)) if len(success)>1 else None,'worst_seed_success':min(success),
                'mean_collisions':float(np.mean([v['mean_collisions'] for v in values])),'mean_timeout':float(np.mean([v['timeout_rate'] for v in values]))})
    learning={'expert_examples':meta['examples'],'expert_fit_examples':meta['fit_examples'],'expert_holdout_examples':meta['holdout_examples'],
        'expert_generation_transitions':meta['generation_environment_transitions'],'supervised_optimizer_updates':state['supervised_optimizer_updates'],
        'ppo_environment_interactions':sum(r['actual_ppo'] for r in rows),'ppo_optimizer_updates':sum(r['ppo_optimizer_updates'] for r in rows),'supervised_wall_seconds':sum(r['supervised_wall_seconds'] for r in rows),
        'ppo_learning_wall_seconds':sum(r['ppo_learning_wall_seconds'] for r in rows),'supervised_cpu_seconds':sum(r['supervised_cpu_seconds'] for r in rows),
        'ppo_learning_cpu_seconds':sum(r['ppo_learning_cpu_seconds'] for r in rows),'expert_data_wall_seconds':meta['wall_seconds'],
        'peak_process_bytes':max(r['peak_process_bytes'] for r in rows)}
    # Reconcile all saved evaluations rather than double charging cached diagnostics on a continuation.
    evaluation_transitions=0
    for path in s.RAW.rglob('*.json'):
        value=s.read(path)
        if not isinstance(value,dict):continue
        groups=[value] if 'aggregate' in value else list(value.values())
        evaluation_transitions+=sum(int(v['aggregate']['total_execution_steps']) for v in groups if isinstance(v,dict) and isinstance(v.get('aggregate'),dict))
    learning['evaluation_environment_transitions']=evaluation_transitions
    integrity=s.preserve()
    metrics={'protocol_sha256':digest,'methods':summaries,'per_seed':comparisons,'gates':gates,'resources':learning,'diagnostics':diagnostics,
        'historical_preservation':integrity,'browser_blocker':'Previously confirmed supported browser host unavailable; not retried. Functional checks retained.',
        'comparability':'A matches original architecture/reward/PPO settings, but full-budget historical99,840/seed versus new24,576 and expert supervision. B has23extra public features. Validation and transition semantics match; resource cost and model representations are not all equivalent.',
        'scope':'Development evaluation only. Horizontal labels; known vertical orientation shift. No final/shift rollout, Stage4/5, DAgger, additional architecture or sweep.',
        'accepted_controller_integration_required':any(gates.values())}
    s.exclusive(s.OUT/'metrics.json',metrics)
    fields=['method','seed','family','success_rate','completion_rate','mean_collisions','collision_rate_per_action','timeout_rate','mean_steps_all','mean_reward_v1','path_efficiency_success_only','stay_fraction']
    with (s.OUT/'comparison.csv').open('x',encoding='utf-8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields,extrasaction='ignore');writer.writeheader();writer.writerows(comparisons)
    state.update(phase='experiments_completed',gates=gates,evaluation_transitions=evaluation_transitions,resources=learning,
        next_action='Integrate only all-seed accepted controllers, then final regression and local commit' if any(gates.values()) else 'No more learning; final regression, compact summary and local commit')
    s.atomic(s.OUT/'state.json',state);plots(metrics,rows);write_summary();s.emit(phase='experiments_completed',gates=gates,resources=learning)


def plots(metrics,rows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    methods=['historical_ppo_matched_mlp','historical_ppo_goal_relative','behavior_cloning','expert_initialized_ppo']
    fig,ax=plt.subplots(figsize=(9,4));x=np.arange(len(methods))
    for offset,f in [(-.18,'id'),(.18,'cross')]:
        y=[next(v['mean_success'] for v in metrics['methods'] if v['method']==m and v['family']==f)*100 for m in methods]
        ax.bar(x+offset,y,.34,label=f)
    ax.axhline(90,color='black',linestyle='--',label='Each-seed threshold');ax.set_ylim(0,100);ax.set_ylabel('Deterministic success (%)')
    ax.set_xticks(x,['Scratch MLP','Scratch +23 features','Behavior cloning','BC + PPO']);ax.legend();fig.tight_layout();fig.savefig(s.OUT/'success_comparison.png',dpi=150);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4))
    for row in rows:
        curve=s.read(s.ROOT/row['directory']/'supervised_curve.json');ax.plot([v['epoch'] for v in curve],[v['holdout']['cross_entropy'] for v in curve],label=str(row['seed']))
    ax.set_xlabel('Supervised epoch');ax.set_ylabel('Training-family holdout cross entropy');ax.legend(title='Seed');fig.tight_layout();fig.savefig(s.OUT/'supervised_holdout.png',dpi=150);plt.close(fig)


def write_summary():
    m=s.read(s.OUT/'metrics.json');data=s.read(s.OUT/'dataset.json');state=s.read(s.OUT/'state.json');r=m['resources']
    test_path=s.RAW/'final_tests.xml';tests='Final regression pending.'
    if test_path.exists():
        suites=list(ET.parse(test_path).iter('testsuite'));n=sum(int(v.get('tests',0)) for v in suites)
        fail=sum(int(v.get('failures',0))+int(v.get('errors',0)) for v in suites);skip=sum(int(v.get('skipped',0)) for v in suites)
        assert fail==skip==0;tests=f'{n} passed; zero failures, errors or skips. Raw XML remains local.'
    best=s.read(s.OUT/'diagnosis.json')['best_balanced_checkpoint'];lines=['# Phase 2E summary','',
        'Implemented training-only A* transition collection, categorical actor imitation and verified actor-only initialization of original-reward PPO.',
        'Original Stage3 MLP: 545 public scalars, separate64x64 Tanh actor/critic,78,598 parameters. No new architecture or shaped reward.',
        'Seeds101/202/303; Adam3e-4/eps1e-5, batch128, at most30epochs, patience5 on scenario-disjoint training-family holdout loss.',
        'PPO matches frozen Phase2D optimizer settings; four128-step environments, positive checkpoints8192/16384/24576. BC critic is untrained; PPO critic/optimizer are fresh.',
        'Exact action logits survive actor transfer and checkpoint reload. Only observations enter the policy; metadata/paths/rewards are not imitation inputs.','',
        f"Expert examples: {r['expert_examples']} ({r['expert_fit_examples']} fit, {r['expert_holdout_examples']} holdout); {len(data['episodes'])} complete missions; all12 horizontal masks.",
        f"Expert generation steps: {r['expert_generation_transitions']}; supervised/PPO updates: {r['supervised_optimizer_updates']}/{r['ppo_optimizer_updates']}; PPO interactions: {r['ppo_environment_interactions']} /73,728.",
        f"Evaluation steps separately: {r['evaluation_environment_transitions']}. Supervised wall/CPU: {r['supervised_wall_seconds']:.2f}/{r['supervised_cpu_seconds']:.2f}s; PPO learning wall/CPU: {r['ppo_learning_wall_seconds']:.2f}/{r['ppo_learning_cpu_seconds']:.2f}s.",
        f"Peak learner process: {r['peak_process_bytes']/2**20:.1f}MiB; expert generation wall: {r['expert_data_wall_seconds']:.2f}s. These are local CPU measurements, not matched training costs.",'',
        '| Method | Horizontal ID success | Vertical cross success |','| --- | --- | --- |']
    for name in ['random','greedy','astar','historical_ppo_matched_mlp','historical_ppo_goal_relative','behavior_cloning','expert_initialized_ppo']:
        values=[next(v for v in m['methods'] if v['method']==name and v['family']==f) for f in ('id','cross')]
        lines.append('| '+name+' | '+' | '.join(f"{v['mean_success']:.1%}"+(f" (worst{v['worst_seed_success']:.0%})" if v['replicates']>1 else '') for v in values)+' |')
    lines+=['','All-seed gates: '+', '.join(k+(' PASS' if v else ' FAIL') for k,v in m['gates'].items())+'.',
        'Unchanged each-seed/both-family gate: success>=90%, mean collisions<=0.5, collisions/action<=0.02, timeout<=10%, zero fallback.',
        'Selected development checkpoints are reused comparisons, not independent final scientific confirmation. Full per-seed metrics, costs, selected/final checkpoint results and action distributions are saved in state.json/comparison.csv and local run records.',
        'Original matched scratch PPO failed learning even on its training stream; orientation shift is not the sole cause. Best historical balanced model: B seed202, checkpoint81920, ID38%/cross31%; B seed101 has highest ID39%.',
        'Direct same-policy historical fit/holdout probes are in diagnosis.json; cumulative sampled training success is not a deterministic generalization estimate.',
        f"Exact-input contradictory expert labels: {data['contradictory_exact_input_labels']}; shortest-path action ties are separately measured. A different optimal action is not necessarily a policy error."]
    for d in m['diagnostics']:
        probe=d['training_family_closed_loop'];teacher=d['teacher_forced'];text=f"{d['method']} seed{d['seed']}: fit/holdout closed-loop {probe['fit']['success_rate']:.0%}/{probe['holdout']['success_rate']:.0%}"
        if teacher:text+=f"; heldout expert-label accuracy {teacher['exact_expert_action_accuracy']:.1%}, shortest-path-action accuracy {teacher['shortest_path_action_accuracy']:.1%}, illegal-action fraction {teacher['invalid_action_fraction_on_expert_states']:.1%}"
        lines.append(text+'.')
    lines+=['Off-demonstration states are absent from BC supervision. Teacher-forced errors can compound in closed loop; these diagnostics describe behavior and do not isolate a unique internal cause.',
        'Horizontal-only expert supervision leaves vertical orientation transfer untrained. Exact/D4 full configurations are disjoint between expert fit/holdout and stored banks; 12 wall masks recur compositionally.',
        'PPO retains the original training generator, whose finite support includes47 rotated/reflected equivalents of the cross bank; full-case identity remains separate. It may revisit BC holdout cases; that subset selects BC only.',
        'No observation, action, termination, reward or loader implementation defect was established by focused contract and transfer checks. No historical metrics were altered.',
        tests,
        f"Integrity: {m['historical_preservation']['protected_manifest_files']} protected files and {m['historical_preservation']['phase2d_raw_artifacts']} Phase2D raw artifacts verified; all committed historical source/evidence preserved.",
        'Browser blocker: supported browser host previously unavailable; no repeated attempt, visual acceptance or screenshots claimed.',
        'No Stage4/5, DAgger, further architectures/sweeps, final/shift rollouts, dependency upgrades, .gitignore change, remote push or publication.',
        'If both methods fail, keep them diagnostic-only. Next separately authorized direction: address demonstrated off-trajectory errors and orientation coverage in a frozen data-coverage study; DAgger is a candidate, not executed.',
        'If a method passes all gates, integrate only its exact accepted checkpoints, preserve pure-controller provenance and recommend Stage4 separately; no automatic progression.']
    assert len(lines)<=100
    (s.OUT/'PHASE2E_SUMMARY.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
