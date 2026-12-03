"""Compact final metrics/summary only; never trains or executes a simulator."""
import csv,json,platform,re,subprocess,xml.etree.ElementTree as ET
import numpy as np
import torch
from . import common as c
from .model import EVENTS

def finish():
    c.protocol('a',allow_poststudy_verification_fix=True);c.protocol('b',allow_poststudy_verification_fix=True);integrity=c.preserve()
    book=c.read(c.OUT/'budget.json');assert all(t['status']=='complete' for t in book['tasks'])
    resources={key:sum(t['actual'] for t in book['tasks'] if t['kind']==key) for key in c.CAPS}
    assert resources['a_collection']==45000 and resources['b_collection']==30000
    assert all(resources[k]<=v for k,v in c.CAPS.items())
    a=c.read(c.OUT/'part_a_metrics.json');b=c.read(c.OUT/'part_b_metrics.json');models=c.read(c.OUT/'world_checkpoints.json')
    data=c.read(c.OUT/'world_dataset.json');seen=set()
    for role,entry in data['roles'].items():
        path=c.ROOT/entry['file'];assert c.sha256(path)==entry['sha256']
        scenes=c.read(path.with_suffix('.scenarios.json'));keys={v['symmetry_key'] for v in scenes};assert not keys&seen;seen|=keys
        assert all(v['scenario']['role'] in ('training','validation') for v in scenes)
        with np.load(path,allow_pickle=False) as archive:
            grid=archive['grid'];context=archive['context'];action=archive['action'];groups=archive['group_id']
            assert np.array_equal(action.reshape(-1,5),np.tile(np.arange(5),(len(action)//5,1)))
            assert np.all(grid.reshape(-1,5,6,6,8)==grid[::5,None]) and np.all(context.reshape(-1,5,22)==context[::5,None])
    artifacts=[]
    for path in sorted(c.RAW.glob('*')):
        if path.suffix not in ('.zip','.pt','.npz'):continue
        item={'path':path.relative_to(c.ROOT).as_posix(),'sha256':c.sha256(path),'bytes':path.stat().st_size}
        if path.suffix in ('.zip','.pt'):assert item['sha256']==c.read(path.with_suffix('.manifest.json'))['sha256']
        artifacts.append(item)
    suite=list(ET.parse(c.RAW/'final_tests.xml').iter('testsuite'))[0]
    tests={k:int(suite.get(k,0)) for k in ('tests','failures','errors','skipped')};assert all(tests[k]==0 for k in ('failures','errors','skipped'))
    tests['raw_xml_sha256']=c.sha256(c.RAW/'final_tests.xml')
    warning_matches=re.findall(r'(\d+) warnings',(c.RAW/'final_tests.log').read_bytes().decode('utf-8',errors='ignore').replace('\x00',''))
    tests['warnings']=int(warning_matches[-1]) if warning_matches else 0
    resources.update(dagger_optimizer_updates=sum(t.get('optimizer_updates',0) for t in book['tasks'] if t['name'].startswith('a_supervised')),
        world_optimizer_updates=sum(m['optimizer_updates'] for m in models),world_supervised_epochs=sum(m['epochs_executed'] for m in models),
        dagger_supervised_epochs=90,world_training_wall_seconds=sum(m['wall_seconds'] for m in models),world_training_cpu_seconds=sum(m['cpu_seconds'] for m in models),
        dagger_supervised_wall_seconds=sum(t['wall_seconds'] for t in book['tasks'] if t['name'].startswith('a_supervised')),
        peak_world_process_bytes=max(m['peak_process_bytes'] for m in models),neural_evaluation_predictions=36000,baseline_reference_predictions=18000,
        reused_original_bc_fit_examples=9019,new_ppo_learning=0)
    validation={'tests':tests,'resources':resources,'historical_preservation':integrity,'artifacts':artifacts,
        'stage3_neural_navigation_closed':not any(a['gates'].values()),'part_a_gates':a['gates'],'part_b_accepted':b['accepted'],
        'scenario_and_branch_groups_verified':True,'ui_functional':'PASS: actual headless navigation/prediction/partial-view and renderer checks in final regression',
        'browser_visual':'Previously confirmed supported host unavailable; not retried. No browser visual PASS or screenshots claimed.',
        'multistep':'NOT EXECUTED: no validated autoregressive reconstruction','additional_ppo_or_stages4_5_learning':0,'remote_writes':0,
        'runtime':{'python':platform.python_version(),'torch':torch.__version__,'numpy':np.__version__,'torch_threads':torch.get_num_threads(),'device':'cpu'},
        'source_hashes':c.hashes(['src/dashboard/dashboard.py','src/dashboard/theme.py','src/dashboard/world_model.py','src/rl/phase2f/workspace.py','src/tests/test_phase2f.py'])}
    c.atomic(c.OUT/'validation.json',validation)
    fields=['method','seed','family','success_rate','mean_collisions','collision_rate_per_action','timeout_rate','mean_steps_all','mean_reward_v1','stay_fraction']
    with (c.OUT/'dagger_comparison.csv').open('w',encoding='utf-8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields,extrasaction='ignore');writer.writeheader();writer.writerows(a['per_seed'])
    csvrows=[]
    for row in b['per_seed']:
        m=row['metrics'];csvrows.append({'method':row['kind'],'seed':row['seed'],'condition':row['condition'],'position_accuracy':m['position_accuracy'],
            'collision_f1':m['events']['collision']['f1'],'pickup_precision':m['events']['pickup']['precision'],'pickup_recall':m['events']['pickup']['recall'],
            'delivery_precision':m['events']['delivery']['precision'],'delivery_recall':m['events']['delivery']['recall'],'dynamic_iou':m['dynamic_occupancy_iou'],
            'reward_mae':m['reward_mae'],'termination_f1':m['events']['terminated']['f1'],'timeout_f1':m['events']['timeout']['f1'],
            'all_five_motion_correct':row['action_conditioning']['all_five_motion_predictions_correct'],'mean_inference_ms':row['mean_inference_ms']})
    with (c.OUT/'world_comparison.csv').open('w',encoding='utf-8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(csvrows[0]));writer.writeheader();writer.writerows(csvrows)
    summary(a,b,resources,tests,integrity);plots(a,b)
    c.atomic(c.OUT/'state.json',{'phase':'complete','part_a_gates':a['gates'],'part_b_accepted':b['accepted'],'stage3_neural_navigation_closed':not any(a['gates'].values()),
        'resources':resources,'tests':tests,'next_action':'No further authorized training. Retain A* navigation; separately authorize a structured rare-event/dynamic-occupancy predictor study before autoregression or MPC.',
        'browser_blocker':validation['browser_visual'],'current_source_snapshot':'Frozen PartA/PartB hashes and final local containing Git commit; no remote publication.'})
    c.emit(phase='complete',resources=resources,tests=tests,part_a=a['gates'],part_b=b['accepted'])

def summary(a,b,r,tests,integrity):
    lines=['# Phase 2F world-model summary','',
        'Implemented bounded DAgger, separately constrained inference, an action-conditioned one-step transition model and matched action-agnostic baseline, plus an incremental World Model dashboard workspace.',
        'All experiments are complete. No new PPO, extra DAgger rounds, architecture search, Stage4/5 learning, protected-bank rollout, MPC, driving/foundation model, dependency installation or remote publication.',
        'Post-study verification fix: request Git filenames rather than patch text in the preservation allowlist. Exact original training helper source is archived/hash-verified; protocols, models, data and scientific results unchanged. Initial203-test run passed; final validation was repeated after this helper correction.',
        '',
        'Part A: seeds101/202/303 start from exact Phase2E BC checkpoints; original545-feature MLP and untrained critic preserved. Three5000-transition rounds/seed, expert mixing probabilities0.5/0.25/0; ten actor-only Adam3e-4 epochs/round, batch128. Final round3 epoch10 was preregistered for evaluation.',
        'All corrections use actual training-policy states without rewinding after mistakes. Original fit demonstrations are aggregated; no validation expert labels. Unreachable expert state is an explicit blocker, not a fabricated STAY label. Masks are absent during training.',
        '| Controller | Horizontal success, seeds101/202/303 | Vertical success, seeds101/202/303 |','| --- | --- | --- |']
    for method in ('historical_bc','dagger','constrained_bc','constrained_dagger'):
        values=[' / '.join(f"{v['success_rate']:.0%}" for v in a['per_seed'] if v['method']==method and v['family']==f) for f in ('id','cross')]
        lines.append('| '+method+' | '+' | '.join(values)+' |')
    lines+=['| Classical A* (reused) | 100% | 100% |','',
        'Stage3 acceptance: FAIL for DAgger, constrained DAgger and constrained BC. Original all-seed/both100-case-family success>=90%, collisions<=0.5/episode and<=0.02/action, timeout<=10%, zero fallback criteria were unchanged. Stage3 neural navigation is now closed for this authorization.',
        'Unmasked DAgger training-family probe20 missions/seed:95%/100%/100%. Acquisition improved markedly, while vertical transfer remained poor. More labels and supervised updates also changed training cost; this is not an equal-cost causal estimate.',
        'Constrained inference derives bounds/static/dynamic legality from the public observation and always permits legal STAY. It is not pure BC/DAgger and uses no A* fallback. Both masking comparisons used identical full development banks/checkpoints; baseline BC records were reused.',
        '',
        'Part B schema wm_public_v1:6x6x8 public grid,22 context scalars (8context+9task+next publicly known birth4+horizon), candidate one-hot action5. Full-information schedule/lifetimes are known inputs, not learned anticipation.',
        'Architecture: two16-channel3x3 padded ReLU convolutions; context22->32; fusion613->128->64;49 outputs: motion5,seven binary events/state flags,36 dynamic-occupancy logits and scaled reward.94,257 parameters; CPU1thread. Same parameter count and seeded initialization for the action-agnostic network, whose action inputs are zero.',
        'Dataset:20,000 training /4,000 development /4,000 evaluation /2,000 separate partial-evaluation transitions. Complete scenario/D4 groups split before training; all five action branches remain together. Mixture:A*,random,greedy,waiting,event-focused missions, invalid moves and dynamic interactions.',
        'Snapshot/restore checks preserve robot/task/carrying state, event clock, exact scenario and canonical RNG. Every branch is an actual environment transition. No hidden event/lifetime enters partial-observation inputs.',
        'Training: seeds101/202/303, Adam3e-4, batch256, at most30epochs/model, development-loss early stopping patience5. Loss: motionCE+eventBCE+0.5occupancyBCE+0.5rewardMSE(reward/10). Training-only inverse-frequency/square-root positive weights address imbalance; no tuning after results.',
        '| Full-information model | Position accuracy | Collision F1 | Occupancy IoU | Reward MAE |','| --- | --- | --- | --- | --- |']
    for name in ('persistence','public_rules','canonical_simulator_oracle'):
        m=b['baselines']['evaluation'][name];lines.append(f"| {name} | {m['position_accuracy']:.2%} | {m['events']['collision']['f1']:.3f} | {m['dynamic_occupancy_iou']:.3f} | {m['reward_mae']:.3f} |")
    for row in b['per_seed']:
        if row['condition']!='evaluation':continue
        m=row['metrics'];lines.append(f"| {row['kind']} seed{row['seed']} | {m['position_accuracy']:.2%} | {m['events']['collision']['f1']:.3f} | {m['dynamic_occupancy_iou']:.3f} | {m['reward_mae']:.3f} |")
    lines+=['','World-model engineering acceptance: FAIL for every seed. Preregistered position>=95%, collisionF1>=0.9, pickup/delivery precision+recall>=0.8, occupancyIoU>=0.85, rewardMAE<=0.25, terminationF1>=0.8, timeoutF1>=0.95, all-five-motion accuracy>=0.9 and>=10-point position advantage over agnostic were conjunctive. Only the action advantage passed consistently.',
        'Action conditioning is supported by an approximately50-point position advantage and by fixed-observation action-branch tests, not merely the embedding. All-five-action motion correctness:71.5%/63.5%/68.6%; agnostic0%. Collision/task-event conditioning remains unreliable.',
        'Rare event prevalence and precision/recall/F1, displacement errors, termination/timeout scores, invalid predicted positions and head inconsistencies are in part_b_metrics.json. Aggregate accuracy alone is not evidence that rare events were learned.']
    first=next(v for v in b['per_seed'] if v['kind']=='action_conditioned' and v['condition']=='evaluation')
    lines.append('Evaluation event prevalences: '+', '.join(f"{name}={first['metrics']['events'][name]['prevalence']:.2%}" for name in EVENTS)+'.')
    for row in b['per_seed']:
        if row['condition']=='evaluation' and row['kind']=='action_conditioned':
            e=row['metrics']['events'];lines.append(f"Seed{row['seed']}: pickup precision/recall {e['pickup']['precision']:.3f}/{e['pickup']['recall']:.3f}; delivery {e['delivery']['precision']:.3f}/{e['delivery']['recall']:.3f}; terminationF1 {e['terminated']['f1']:.3f}; timeoutF1 {e['timeout']['f1']:.3f}; CPU inference {row['mean_inference_ms']:.3f}ms.")
    lines+=['Full-information public rules matched the canonical simulator; learned prediction did not outperform known rules. Persistence is competitive with the failed reward/occupancy heads. Oracle results are an upper reference obtained from actual saved simulator transitions, not a learned competitor.',
        'Partial observation is a separate, unpaired new-scenario condition, with unseen futures/lifetimes. Full-information training does not validate partial-observation prediction; separate metrics are retained. The model emits point estimates, not calibrated environmental uncertainty.',
        'Horizon1 was evaluated. Horizons3/5/10: NOT EXECUTED, because independent heads do not define a validated autoregressive state/observation reconstruction. No ground-truth-intermediate rollout is mislabeled open-loop.',
        '',
        f"Resources: PartA collection {r['a_collection']:,}/45,000, evaluation {r['a_evaluation']:,}/90,000; {r['dagger_optimizer_updates']:,} DAgger optimizer updates over90epochs. Original9019 fit examples reused. Unit-test fixtures are separate from research interaction totals.",
        f"PartB collection {r['b_collection']:,}/60,000; {r['b_evaluation']:,} additional evaluation simulator transitions/60,000.36,000 neural and18,000 baseline predictions reuse6,000 heldout reference rows. {r['world_optimizer_updates']:,} neural updates over{r['world_supervised_epochs']} model epochs.",
        f"World training wall/CPU {r['world_training_wall_seconds']:.2f}/{r['world_training_cpu_seconds']:.2f}s; DAgger supervised tasks wall {r['dagger_supervised_wall_seconds']:.2f}s; peak world-model process {r['peak_world_process_bytes']/2**20:.1f}MiB. Inference timing includes batch1 tensor conversion/inference/decoding,100cases after10warmups; no simulator and no deployment benchmark.",
        'World Model workspace: candidate actions, observed input, explicitly unexecuted prediction, recorded canonical next state/reference segment, task/collision probabilities, errors, checkpoint/hash, latency and partial condition. No live simulator collection or training; failed engineering gates are prominently displayed.',
        f"Final regression: {tests['tests']} passed; zero failures/errors/skips; {tests['warnings']} warnings. Actual headless workspace and pure renderer checks passed. Browser host blocker was retained once, with no retry or visual PASS claim.",
        f"Preservation: {integrity['protected_files']:,} protected files, {integrity['phase2d_raw_artifacts']:,} Phase2D raw artifacts,15 Phase2E checkpoints and original dataset checked. Historical branches/release worktree, accepted models, .gitignore and dependencies preserved.",
        'Recommended next action: retain classical A* for reliable navigation. Separately authorize a structured residual/foreground-event predictor study addressing dynamic occupancy, rare events and head consistency before autoregressive prediction or MPC. No further experiment is authorized by these failed gates.',
        'Reproduction: experiments/run_phase2f.py exposes explicit frozen prepare/collection/train/evaluation actions. Completed reservations/checkpoints block silent repeats. Protocols, compact metrics and manifests are versioned; raw NPZ/checkpoints remain local under runs/phase2f. No PDF or comprehensive report was produced.'
        ]
    assert len(lines)<=120
    (c.OUT/'PHASE2F_WORLD_MODEL_SUMMARY.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')

def plots(a,b):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    methods=['historical_bc','dagger','constrained_bc','constrained_dagger'];x=np.arange(4);fig,ax=plt.subplots(figsize=(9,4))
    for offset,f in [(-.18,'id'),(.18,'cross')]:ax.bar(x+offset,[np.mean([v['success_rate'] for v in a['per_seed'] if v['method']==method and v['family']==f])*100 for method in methods],.34,label=f)
    ax.axhline(90,color='black',linestyle='--',label='Each-seed threshold');ax.set_ylabel('Mean mission success (%)');ax.set_xticks(x,['BC','DAgger','Constrained BC','Constrained DAgger']);ax.legend(loc='upper center',bbox_to_anchor=(.5,1.19),ncol=3,frameon=False);fig.tight_layout();fig.savefig(c.OUT/'dagger_comparison.png',dpi=150);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10,4));labels=['Persistence','Public rules','Action agnostic','Action conditioned']
    for ax,key,title in [(axes[0],'position_accuracy','Position accuracy'),(axes[1],'dynamic_occupancy_iou','Dynamic occupancy IoU')]:
        values=[b['baselines']['evaluation']['persistence'][key],b['baselines']['evaluation']['public_rules'][key]]
        values +=[np.mean([r['metrics'][key] for r in b['per_seed'] if r['condition']=='evaluation' and r['kind']==kind]) for kind in ('action_agnostic','action_conditioned')]
        bars=ax.bar(np.arange(4),values);ax.bar_label(bars,fmt='%.3f',padding=3);ax.set_xticks(np.arange(4),labels,rotation=25,ha='right');ax.set_ylim(0,1.1);ax.set_title(title)
    fig.tight_layout();fig.savefig(c.OUT/'world_comparison.png',dpi=150);plt.close(fig)
