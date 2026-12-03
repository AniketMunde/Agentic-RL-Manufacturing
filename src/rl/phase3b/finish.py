"""Compact finalization only. No learning or simulator calls."""
import csv,json,platform,re,xml.etree.ElementTree as ET
import numpy as np
import torch
from . import common as c
from .study import load
from .evaluate import one_step,evaluation_arrays
from ..phase2f.model import baseline as state_persistence,metrics as legacy_metrics

def run():
    c.protocol();integrity=c.preserve();metrics=c.read(c.OUT/'metrics.json');planning=c.read(c.OUT/'planning.json');data=load('evaluation')
    for item in [*metrics['baselines'].values(),*metrics['learned']]:
        measured=item['mechanics']
        assert all(measured[name]==0 for name in ('invalid_predicted_position_rate','collision_motion_inconsistency','pickup_delivery_simultaneous_rate','termination_progress_inconsistency'))
    expected=evaluation_arrays(data);persist=legacy_metrics(state_persistence({**data,**expected},False),expected)
    current=data['grid'][:,:,:,1]>.5;future=data['next_grid'][:,:,:,1]>.5;oracle=np.stack([future&~current,current&~future],-1).astype(np.float32)
    oracle_score=one_step(data,oracle)
    c.atomic(c.OUT/'additional_baselines.json',{'state_persistence':persist,'privileged_reference_occupancy_oracle':oracle_score,
        'oracle_scope':'Actual saved canonical next occupancy injected for an upper reference, never supplied to learned forecasting or planning.'})
    book=c.read(c.OUT/'budget.json');assert all(r['status']=='complete' for r in book['tasks']);resources={k:sum(r['actual'] for r in book['tasks'] if r['kind']==k) for k in c.CAPS}
    assert resources['collection']<=40000 and resources['evaluation']<=30000
    models=c.read(c.OUT/'models.json');learning_wall=sum(r['learning_wall_seconds'] for r in models);assert learning_wall<=7200 and len(models)==3 and all(r['epochs']<=30 for r in models)
    resources.update(learning_wall_seconds=learning_wall,learning_cpu_seconds=sum(r['learning_cpu_seconds'] for r in models),supervised_optimizer_updates=sum(r['updates'] for r in models),model_epochs=sum(r['epochs'] for r in models),new_configurations=1,policy_training=0)
    artifacts=[]
    for path in c.RAW.glob('*'):
        if path.suffix in ('.npz','.pt','.pkl'):artifacts.append({'file':path.relative_to(c.ROOT).as_posix(),'sha256':c.sha256(path),'bytes':path.stat().st_size})
    for r in models:assert c.sha256(c.ROOT/r['file'])==r['sha256']
    seen=set()
    from .study import blocked_keys,scene
    from ..phase2d.banks import symmetry_key
    blocked=blocked_keys()
    for role,entry in c.read(c.OUT/'dataset.json')['roles'].items():
        path=c.ROOT/entry['file'];assert c.sha256(path)==entry['sha256'];cases=c.read(path.with_suffix('.scenarios.json'));keys={row['symmetry_key'] for row in cases}
        assert not keys&seen and not keys&blocked;seen|=keys
        with np.load(path,allow_pickle=False) as archive:
            assert not archive['grid'][:,:,:,2].any() and np.all(archive['context'][:,6]==0)
            ids=archive['scenario_index'];steps=archive['step'];hist=archive['history'];valid=archive['valid'];dynamic=archive['grid'][:,:,:,1]
            assert np.array_equal(hist[:,-1],dynamic)
            for i in range(1,len(ids)):
                if ids[i]==ids[i-1]:assert steps[i]==steps[i-1]+1 and np.array_equal(hist[i,:-1],hist[i-1,1:])
    for role,indices in [('rollout',range(50000,50040)),('planning',range(60000,60024))]:
        keys={symmetry_key(scene(i,role)) for i in indices};assert len(keys)==len(indices) and not keys&seen and not keys&blocked;seen|=keys
    suites=list(ET.parse(c.RAW/'final_tests.xml').iter('testsuite'));tests={k:sum(int(r.get(k,0)) for r in suites) for k in ('tests','failures','errors','skipped')};assert all(tests[k]==0 for k in ('failures','errors','skipped'))
    text=(c.RAW/'final_tests.log').read_bytes().decode('utf-8',errors='ignore').replace('\x00','');warnings=re.findall(r'(\d+) warnings',text);tests['warnings']=int(warnings[-1]) if warnings else 0
    tests['xml_sha256']=c.sha256(c.RAW/'final_tests.xml')
    validation={'tests':tests,'resources':resources,'historical_preservation':integrity,'artifacts':artifacts,'scenario_D4_and_temporal_role_leakage_checks':'PASS',
        'canonical_refactor':'Pure expiry/birth and mechanics shared; reference tests compare the old66dce57 implementation directly. No historical metrics changed.',
        'reconstruction':metrics['reconstruction'],'learned_environment_accepted':metrics['learned_environment_accepted'],'learned_mpc_permitted':metrics['learned_mpc_permitted'],
        'browser_visual':'Previously confirmed host unavailable; not retried. Headless/renderer checks only.',
        'runtime':{'python':platform.python_version(),'torch':torch.__version__,'threads':torch.get_num_threads(),'device':'cpu'},
        'remote_writes':0,'new_pdf_or_comprehensive_report':False}
    c.atomic(c.OUT/'validation.json',validation)
    rows=[]
    for name,value in metrics['baselines'].items():rows.append({'method':name,'seed':'reference',**value['events'],'mechanics':value['mechanics']})
    for row in metrics['learned']:rows.append({'method':'learned','seed':row['seed'],**row['events'],'mechanics':row['mechanics']})
    fields=['method','seed','birth_brier','birth_ece','removal_brier','removal_ece','balanced_brier','position_accuracy','occupancy_nonempty_iou','reward_mae']
    with (c.OUT/'comparison.csv').open('w',encoding='utf-8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
        for r in rows:writer.writerow({'method':r['method'],'seed':r['seed'],'birth_brier':r['birth']['brier'],'birth_ece':r['birth']['ece'],'removal_brier':r['removal']['brier'],'removal_ece':r['removal']['ece'],'balanced_brier':r['balanced_brier'],
            'position_accuracy':r['mechanics']['position_accuracy'],'occupancy_nonempty_iou':r['mechanics']['occupancy_iou_actual_nonempty'],'reward_mae':r['mechanics']['reward_mae']})
    summary(metrics,planning,resources,tests,integrity);plots(metrics)
    c.atomic(c.OUT/'state.json',{'phase':'complete','resources':resources,'tests':tests,'learned_environment_accepted':metrics['learned_environment_accepted'],'reconstruction_passed':metrics['reconstruction']['passed'],
        'learned_mpc_permitted':metrics['learned_mpc_permitted'],'policy_navigation_status':'Historical Stage3 remains unaccepted and closed; A* retained',
        'next_action':'No additional training under this authorization. Retain classical navigation and calibrated public-data hazard references; separately authorize any new predictor or planner study.'})
    c.emit(phase='complete',resources=resources,tests=tests,learned_accepted=metrics['learned_environment_accepted'])

def summary(m,p,r,t,integrity):
    models=c.read(c.OUT/'models.json');diag=c.read(c.OUT/'historical_diagnosis.json')
    mpc_status=p.get('learned_mpc',p.get('status','NOT EXECUTED'))
    if not m['learned_mpc_permitted'] and m['reconstruction']['passed'] and all(row.get('multistep_gate',False) for row in m['learned']):
        mpc_status='NOT EXECUTED: learned environmental-value gate failed; reconstruction and all multi-step engineering gates passed'
    lines=['# Phase 3B summary','',
        'Implemented public_transition_v2 state/observation reconstruction; shared pure canonical expiry/birth and action/task mechanics; a residual birth/removal temporal predictor; matched one-step and genuinely open-loop particle forecasts; conditional predictive-planning references; incremental World Model UI.',
        'Historical Phase3A/wm_public_v1 failure and Stage3 policy nonacceptance remain unchanged. No PPO/BC/DAgger/masking or Stage4/5 policy training, protected final/shift rollout, dependency upgrade, push, PDF or comprehensive report.',
        '',
        'Diagnosis used old training/development rows, not untouched evaluation. Foreground occupancy was1.65% of cells; old foreground medians were approximately0.12-0.16 against threshold0.5. Birth/persistence/removal errors, empty/nonempty performance, event false positives/negatives and head contradictions are in historical_diagnosis.json.',
        'Old full-information inputs contain lifetimes/next births, and old public rules matched the oracle: no event-target-ordering defect established. Sparse foreground, low probabilities and contradictory independent heads were all observed; imbalance was not assumed to be the sole cause.',
        'All five candidate actions had identical environmental occupancy targets. Observable age removal frequencies were approximately0%,35%,50%,95%; this justifies short history for persistence/removal. Candidate actions remain excluded from the exogenous-event network.',
        '',
        'Known rule-derived outputs: legal movement, robot/collision consequences, ordered pickup/delivery/carrying/task progress, remaining budget, external reward, success/timeout. Shared mechanics preserve canonical order: expiry -> birth -> action -> task event -> termination. Prediction never calls the hidden simulator oracle.',
        'Learned outputs: conditional visible-birth/removal probabilities relative to current occupancy. Births onto already-occupied cells are latent and can extend occupancy; the target is visible foreground change. Static cells and invalid occupancy are structurally excluded.',
        'Main new condition: partial6x6 one-task scenarios, horizon40, independent Bernoulli0.08 births/step at uniform nonstatic cells, lifetimes uniform2..4. No future schedules/lifetimes/hidden RNG enter inputs; no artificial predictability was introduced. Independent future births have irreducible location/timing uncertainty.',
        f"One configuration, {models[0]['parameters']:,} parameters: shared per-cell GRU(5,16), MLP16->16->2. Four occupancy observations, valid-frame mask/static/free-cell fraction and relative history slot. Actions are recorded for transitions but not supplied to exogenous forecasting.",
        'Seeds101/202/303; Adam1e-3, batch256, at most30epochs, patience5, development balanced conditional Brier selection. Equal macro birth/removal conditional BCE handles scarce foreground without improper positive reweighting; train-frequency output-bias initialization.',
        'New data20,000 train /5,000 development /5,000 evaluation transitions. Complete scenario/D4 groups and overlapping history windows remain in one role. Old30,000-transition data/checkpoints reused for diagnosis and compatible baseline evaluation, not modified.',
        '',
        '| Matched partial predictor | Birth Brier | Removal Brier | Balanced Brier | Nonempty occupancy IoU |','| --- | --- | --- | --- | --- |']
    for name,value in m['baselines'].items():
        e=value['events'];lines.append(f"| {name} | {e['birth']['brier']:.5f} | {e['removal']['brier']:.5f} | {e['balanced_brier']:.5f} | {value['mechanics']['occupancy_iou_actual_nonempty']:.3f} |")
    for row in m['learned']:
        e=row['events'];lines.append(f"| learned seed{row['seed']} | {e['birth']['brier']:.5f} | {e['removal']['brier']:.5f} | {e['balanced_brier']:.5f} | {row['mechanics']['occupancy_iou_actual_nonempty']:.3f} |")
    lines+=['',f"Learned environmental-value acceptance: {'PASS' if m['learned_environment_accepted'] else 'FAIL'}. Frozen all-seed criterion:>=5% Brier gain versus constant-frequency reference AND>=2% versus empirical-age hazard, birthECE<=0.01 and removalECE<=0.08. No thresholds changed.",
        'A perfect reconstruction or mechanical metric is rule-derived, not neural success. The privileged next-occupancy oracle is an explicitly labeled upper reference in additional_baselines.json and never supplies learned/planned future states.',
        'State persistence and reused94,257-parameter action-conditioned wm_public_v1 are scored on the same new partial transitions. Old CNN training used full information and clock-fixed births, so this is not an equal-information/equal-cost training comparison. New baselines/structured methods share exact reference transitions.',
        'Event precision/recall/F1, prevalence, Brier and10-bin ECE, position, collision, pickup/delivery, reward, timeout/termination, foreground/nonempty IoU, false-positive rate and cross-component consistency are saved. Empty unions count as IoU1 in aggregate; actual-nonempty IoU is reported separately.',
        f"Reference-occupancy reconstruction: {m['reconstruction']['examples']:,} cases, {m['reconstruction']['mismatches']} mismatches. Pure transition extraction additionally tested directly against the pre-refactor canonical implementation, including task order, carrying, scheduled births/expiry and terminal boundaries.",
        '',
        'Open loop:40 frozen new cases, three observed warmup steps, fixed public-static-route/random action sequences. After initialization all intermediate states/history are predicted; no oracle corrections. Point forecasts use0.5 changes and at mostone birth;16 particles sample one categorical birth and conditional removals with fixed seeds. Particle frequencies approximate distributions; point forecasts are not calibrated probabilities.',
        '| Learned seed | Horizon | Position accuracy | Occupancy Brier | Cumulative reward MAE | Terminal error |','| --- | --- | --- | --- | --- | --- |']
    for row in m['learned']:
        for horizon,value in m['multistep'].get('learned_'+str(row['seed']),{}).items():lines.append(f"| {row['seed']} | {horizon} | {value['position']:.2%} | {value['occupancy_brier']:.5f} | {value['reward_error']:.3f} | {value['termination_error']:.2%} |")
    lines+=['Frozen multi-step gate:H1 position>=98%, H10>=90%, H10 rewardMAE<=1.5, terminal error<=10%, invalid0, occupancy Brier<=1.02x age-hazard reference. Foreground IoU/error accumulation, collision error and task progress are retained by horizon. Sampling independence is an approximation, including hidden rebirth extensions.',
        '',
        'MPC: '+mpc_status+'.',
        p.get('public_rule_mpc','Public planning not executed.')+'.',
        'Public MPC uses horizon3 and125 candidate sequences, shared pure predicted states, explicit canonical collision/time/task rewards and terminal0.2x public-static BFS mission-distance cost. Only the selected first action executes; plans recompute from the next observed state. No simulator lookahead, no oracle planner.',
        '| Controller | Missions | Success | Collisions/mission | External reward | Planning ms |','| --- | --- | --- | --- | --- | --- |']
    for value in p.get('controllers',[]):lines.append(f"| {value['method']} | {value['missions']} | {value['success_rate']:.2%} | {value['mean_collisions']:.3f} | {value['mean_external_reward']:.3f} | {value['mean_planning_ms'] if value['mean_planning_ms'] is not None else 'n/a'} |")
    lines+=['All planner references share the same24 frozen partial-observation scenarios and information access. Small development comparisons do not establish MPC superiority.',
        '',
        f"Resources: {r['collection']:,}/40,000 new collection and {r['evaluation']:,}/30,000 new simulator evaluation interactions; {r['model_epochs']} total model epochs, {r['supervised_optimizer_updates']:,} optimizer updates, learning wall/CPU {r['learning_wall_seconds']:.2f}/{r['learning_cpu_seconds']:.2f}s of7200s. No policy learning. Unit-test fixtures are separate.",
        'UI: World Model -> Structured temporal. Known/learned indicators, occupancy changes/probabilities, horizon1/3/5/10, predicted versus recorded paths, uncertainty/errors, model/checkpoint/status and actual recorded planner candidates/selected actions. Read-only saved references; zero new UI simulator transitions.',
        f"Final regression: {t['tests']} passed, zero failures/errors/skips, {t['warnings']} warnings. Headless navigation, no-oracle feedback tests and renderer checks passed. Browser host blocker retained once; no repeated attempt, screenshots or visual PASS claim.",
        f"Preservation: {integrity['protected_files']:,} protected files, {integrity['phase2d_raw_artifacts']:,} Phase2D raw artifacts,15 Phase2E checkpoints and28 Phase2F artifacts verified. Historical results/models/banks/release worktree retained; .gitignore and dependencies unchanged.",
        'Remaining limitations: future independent births are not exactly anticipatable; rare/overlapping latent births and limited particle/scenario counts limit calibration claims. Perfect mechanical validity is imposed by known rules. The age-hazard reference can already capture much of the available persistence signal.',
        'Next recommendation: retain A* and calibrated public-data hazard references. Require a separately authorized question with additional observable predictive signal or uncertainty-aware decision value before new neural training or learned MPC. Do not reopen Stage3 policies or extend completed budgets.',
        'Reproduce via explicit experiments/run_phase3b.py actions and frozen protocol; completed reservations block repeats. Checkpoints/data remain local in runs/phase3b. One concise summary only; no PDF.'
        ]
    assert len(lines)<=100
    (c.OUT/'PHASE3B_SUMMARY.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')

def plots(m):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    names=list(m['baselines'])+[str(r['seed']) for r in m['learned']]
    scores=[m['baselines'][n]['events']['balanced_brier'] for n in m['baselines']]+[r['events']['balanced_brier'] for r in m['learned']]
    fig,ax=plt.subplots(figsize=(8,4));bars=ax.bar(names,scores);ax.bar_label(bars,fmt='%.4f',padding=3);ax.set_ylim(0,max(scores)*1.25);ax.set_ylabel('Balanced conditional Brier (lower is better)');fig.tight_layout();fig.savefig(c.OUT/'event_calibration.png',dpi=150);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(9,4))
    for method,values in m['multistep'].items():
        horizons=list(map(int,values));axes[0].plot(horizons,[v['position'] for v in values.values()],label=method);axes[1].plot(horizons,[v['occupancy_brier'] for v in values.values()],label=method)
    axes[0].set_ylabel('Position accuracy');axes[1].set_ylabel('Occupancy Brier');axes[0].set_ylim(0,1.05)
    for ax in axes:ax.set_xlabel('Open-loop horizon');ax.set_xticks([1,3,5,10])
    axes[1].legend(fontsize=7);fig.tight_layout();fig.savefig(c.OUT/'open_loop.png',dpi=150);plt.close(fig)
