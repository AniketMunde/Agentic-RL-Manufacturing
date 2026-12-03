"""Read-only scientific finalization; never runs a controller or simulator."""
import json,re,subprocess,xml.etree.ElementTree as ET
import numpy as np
from .benchmark import validate,paired
from .service import ROOT,RAW,OUT,CONTROLLERS
from ..combined.control import read,atomic
from ..phase2.protocol import sha256,source_hash

MODIFIED={'src/api/main.py','src/dashboard/dashboard.py','src/dashboard/theme.py',
          'src/dashboard/world_model.py','src/tests/test_phase2d_ui.py',
          'src/tests/test_phase2f.py','src/tests/test_phase3b.py'}

def git(*args,cwd=ROOT):
    return subprocess.check_output(['git','-c','core.safecrlf=false',*args],cwd=cwd).decode().strip()

def preservation():
    from ..phase2d.protocol import preservation as original_manifest
    protected=original_manifest()
    old=read(ROOT/'reports/rehabilitation_phase2d/evidence/artifact_index.json')['files']
    for row in old:assert sha256(ROOT/row['path'])==row['sha256'],row['path']
    counts={}
    for name in ('rehabilitation_phase2e','rehabilitation_phase2f','phase3b'):
        value=read(ROOT/'reports'/name/'validation.json')
        artifacts=value.get('checkpoints',value.get('artifacts',[]))
        for row in artifacts:
            path=row.get('checkpoint',row.get('path',row.get('file')))
            assert sha256(ROOT/path)==row['sha256'],path
        counts[name]=len(artifacts)
    data=read(ROOT/'reports/rehabilitation_phase2e/dataset.json')
    assert sha256(ROOT/data['file'])==data['sha256']
    changes=set(git('diff','--name-only','--diff-filter=MDRT','800478c','--').splitlines())
    assert changes<=MODIFIED,sorted(changes-MODIFIED)
    expected={'main':'ab62bdaacfe5fe227d92769b406758b987884f82',
              'rehabilitation/phase3b':'800478c57769c541933f9b43f8d6a73fd42b9b9f',
              'rehabilitation/phase2f-worldmodel':'66dce57b97ef1d55d7fb1acfc328947c68783076',
              'rehabilitation/phase2e':'7a51b8b39d975299212d2e22eae9c7b8cc596e12',
              'rehabilitation/phase2d':'0aa493331afe08ffeca87cf760cc7b302adac222',
              'release/phase2':'c014dc235bb2d47b370391a565bf393d29a59531'}
    for ref,commit in expected.items():assert git('rev-parse',ref)==commit,ref
    release=ROOT/'runs/publication_release'
    assert git('rev-parse','HEAD',cwd=release)==expected['release/phase2']
    assert not git('status','--porcelain',cwd=release),'Historical release worktree changed'
    return {'protected_files':protected,'phase2d_raw_artifacts':len(old),
            'artifact_counts':counts,'phase2e_dataset_verified':True,
            'historical_refs_verified':expected,'historical_release_worktree_clean':True,
            'tracked_modifications_allowed':sorted(MODIFIED),
            'root_README_gitignore_dependencies_notices_unchanged':True}

def tests():
    suites=list(ET.parse(RAW/'final_tests.xml').iter('testsuite'))
    result={k:sum(int(r.get(k,0)) for r in suites) for k in ('tests','failures','errors','skipped')}
    assert result['tests']>=225 and not any(result[k] for k in ('failures','errors','skipped')),result
    log=(RAW/'final_tests.log').read_bytes().decode('utf-8',errors='ignore').replace('\x00','')
    warnings=re.findall(r'(\d+) warnings',log)
    result.update(warnings=int(warnings[-1]) if warnings else 0,xml_sha256=sha256(RAW/'final_tests.xml'))
    return result

def plot(metrics):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    labels=['A*','Greedy','Deterministic','Risk-neutral','Risk-aware']
    groups=list(metrics['conditions'])
    scores=np.array([[metrics['conditions'][g][k]['success_rate'] for k in CONTROLLERS] for g in groups])
    fig,axes=plt.subplots(1,2,figsize=(11,4),gridspec_kw={'width_ratios':[1.5,1]})
    axes[0].imshow(scores,vmin=0,vmax=1,cmap='Blues',aspect='auto')
    axes[0].set_xticks(range(5),labels,rotation=25,ha='right');axes[0].set_yticks(range(len(groups)),[g.replace('_',' ') for g in groups])
    for row in range(len(groups)):
        for col in range(5):axes[0].text(col,row,f'{scores[row,col]:.0%}',ha='center',va='center',color='white' if scores[row,col]>.6 else '#18283b')
    axes[0].set_title('Matched development mission success')
    times=[metrics['summaries'][k]['latency_p95_ms'] for k in CONTROLLERS]
    bars=axes[1].barh(labels,times,color='#326b9a');axes[1].set_xscale('log');axes[1].invert_yaxis()
    axes[1].bar_label(bars,fmt='%.3f',padding=3,fontsize=9);axes[1].set_xlim(.05,100)
    axes[1].set_xlabel('p95 measured controller act time (ms; log scale)');axes[1].set_title('Local CPU, all conditions')
    fig.tight_layout();fig.savefig(OUT/'planning_comparison.png',dpi=150);plt.close(fig)

def summary(m,resource,t,integrity,runtime):
    primary=m['paired_aware_vs_astar']['primary'];all_pair=m['paired_aware_vs_astar']['all']
    lines=['# Phase 4 summary','',
        'Completed non-neural uncertainty-aware predictive planning and the five-workspace manufacturing application. Stage3 neural navigation and both neural world-model failures remain historical, unaccepted research. No training, final/shift bank execution, dependency changes, remote publication or PDF.',
        '',
        'Frozen before the single benchmark: horizon3;125 lexicographic sequences;16 environmental particles; common random numbers; empirical age-hazard predictor; risk coefficients0/5. Expected negative external reward +0.2 terminal public-static mission distance + coefficient times horizon collision probability. Ties within1e-9 follow UP/DOWN/LEFT/RIGHT/STAY. Only the first action executes, followed by replanning. No hidden simulator future, lifetime or RNG access; no fallback.',
        'Development bank:84 unique partial6x6 missions (primary24; static/narrow/temporary blockage/high activity/long multitask12 each). Stress conditions are reported separately. All five controllers receive identical public observations and immutable exogenous event streams; overlapping actual event sequences were checked equal. Historical banks were excluded by exact/D4 grouping before execution.',
        '',
        '| Controller | Success /84 | Collisions/mission | Reward | p95 action ms |',
        '| --- | ---: | ---: | ---: | ---: |']
    for k,v in m['summaries'].items():
        lines.append(f"| {k} | {round(v['success_rate']*84)}/84 | {v['mean_collisions']:.3f} | {v['external_reward']:.3f} | {v['latency_p95_ms']:.3f} |")
    lines+=['',
        'Decision-value acceptance: FAIL. Primary A*/deterministic/risk-neutral/risk-aware all24/24 success and zero collisions; greedy13/24. No primary success or collision improvement over A*. Frozen criterion required >=5point success gain or >=0.1 fewer collisions with a paired95%CI excluding zero, no material success/collision/reward degradation and p95<=500ms. No post-result tuning.',
        f"Risk-aware minus A*, primary: success delta {primary['success']['mean_difference']:.3f},95%CI {primary['success']['paired_bootstrap95']}; collisions delta {primary['collisions']['mean_difference']:.3f},95%CI {primary['collisions']['paired_bootstrap95']}. Degenerate intervals describe observed pairs, not proof of population equivalence.",
        f"All-condition collision delta {all_pair['collisions']['mean_difference']:.3f},95%CI {all_pair['collisions']['paired_bootstrap95']}; reward delta {all_pair['reward']['mean_difference']:.3f},95%CI {all_pair['reward']['paired_bootstrap95']}. Paired2000-resample scenario bootstrap seed4401; separate condition comparisons in validation.json. Exploratory development estimates, no multiplicity-adjusted confirmatory claim.",
        'Risk calibration compares first-action predicted risk with the actual executed first action. Horizon-any risk is not scored against a counterfactual unreplanned rollout. Path efficiency uses the public-static shortest mission length divided by successful actual steps; failed-mission efficiency is excluded and completion/timeouts remain visible.',
        '',
        f"Resources:420 matched runs,84 unique missions; {resource['benchmark_simulator_transitions']:,} benchmark +{resource['transport_validation_simulator_transitions']} transport-validation transitions = {resource['total_non_fixture_simulator_transitions']:,}/30,000; {resource['benchmark_wall_seconds']:.2f}s benchmark +{resource['transport_validation_summed_request_wall_seconds']:.2f}s summed concurrent request wall, below3600s. Unit-test fixtures are separate. {resource['imagined_mechanical_transitions']:,} imagined mechanical transitions, {resource['environmental_prediction_calls']:,} environmental calls, zero neural updates. Particle planner uses2480 imagined transitions and48 forecast calls per decision. Frozen benchmark counters record155 deterministic candidate transitions; final resource accounting additionally includes3 occupancy-propagation transitions per deterministic decision.",
        f"Local process health-ready startup: API {runtime['api']['health_ready_wall_seconds']:.2f}s, Streamlit {runtime['streamlit']['health_ready_wall_seconds']:.2f}s. API health median/p95 {np.median(runtime['api']['health_latency_ms']):.2f}/{np.quantile(runtime['api']['health_latency_ms'],.95):.2f}ms; concurrent mission responses {', '.join(format(r['mission_response_ms'],'.1f') for r in runtime['api']['concurrent_missions'])}ms. Sampled process peak working sets: API {runtime['api']['owned_process_peak_bytes']/2**20:.1f}MiB, Streamlit {runtime['streamlit']['owned_process_peak_bytes']/2**20:.1f}MiB. Streamlit health/root checks do not measure an executed browser session; no real-time/production claim.",
        '',
        'Application: Overview distinguishes supported A*, scoped accepted Stage1/2 PPO and failed experiments; Mission Control runs canonical missions and explicitly labeled recorded replay with pause/resume/step/reset/speed; Predictive Planning shows actual candidate costs, selected actions, modal predicted paths and occupancy probabilities; Model Evaluation separates compatible historical studies and current stress conditions; Diagnostics exposes provenance, event logs, measured API status and errors. Existing backend APIs retained; /planning/catalog and strict bounded /planning/run added.',
        f"Validation: {t['tests']} tests passed, zero failures/errors/skips; {t['warnings']} existing dependency/deprecation warnings. Includes all five headless workspaces, renderer checks, actual mission/replay reset, API/canonical consistency, hidden-future invariance, seeded particles, objective separation and deadline enforcement. Actual loopback API concurrent missions passed; invalid input422 followed by successful catalog request; owned servers stopped.",
        f"Preservation: {integrity['protected_files']:,} protected files, {integrity['phase2d_raw_artifacts']:,} old raw artifacts,15 Phase2E checkpoints/dataset,28 Phase2F artifacts and7 Phase3B artifacts verified by existing manifests. Historical refs and sanitized release worktree unchanged. Root README, .gitignore, dependencies and notices unchanged; launch instructions below are current. No private Git ancestry was exported.",
        'Browser status: BLOCKED. One executed availability check returned no supported browser surfaces and browser access host unavailable; no native fallback, screenshots or visual acceptance. Headless checks do not substitute for visual acceptance.',
        '',
        'Launch from repository root in separate PowerShell terminals:',
        '```powershell',
        '$py310 = "$env:LOCALAPPDATA/Programs/Python/Python310/python.exe"',
        '& $py310 -m streamlit run src/dashboard/dashboard.py --server.address 127.0.0.1 --server.headless true --server.port 8505 --browser.gatherUsageStats false',
        '# Optional API, in a second terminal:',
        '& $py310 -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000',
        '```',
        'Open http://127.0.0.1:8505. Manual visual acceptance at1366x768 and1920x1080: verify five-workspace navigation/readability/no overflow; start an A* and a probabilistic development mission; check task/obstacle/trajectory rendering; reset/step/pause/resume recorded replay; inspect selected first action, predicted path/probabilities; inspect event/provenance logs and unavailable API/error states.',
        '',
        'Reproduce software checks with python -m pytest -q. experiments/run_phase4.py prepare/benchmark are explicit frozen one-shot actions; completed budgets block reruns. finish only verifies saved evidence and regenerates this compact summary/plot. Local raw records/examples are indexed in validation.json, not release checkpoints.',
        'Limitations:16 particles and horizon3 may miss rare futures; conditional independent removals and hidden rebirth extensions approximate true events. Frozen empirical hazards are deliberately misspecified in high-activity stress. Small development banks do not establish population reliability; no protected final evaluation or physical/autonomous-driving validation. Modal coordinates are representative marginals and may not form a realizable single-particle trajectory.',
        'Recommendation: retain A* as the default supported operational controller. Keep deterministic MPC as a development reference and probabilistic MPC as an experimental capability with failed decision-value gate. Close this experiment without tuning or more training. Proceed only to separately authorized final validation/application release preparation; browser visual acceptance remains outstanding.'
    ]
    assert len(lines)<=100
    (OUT/'PHASE4_SUMMARY.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')

def run():
    p=validate();integrity=preservation();t=tests();m=read(OUT/'metrics.json');b=read(OUT/'budget.json')
    runtime=read(OUT/'runtime_validation.json');browser=read(OUT/'browser_validation.json')
    rows=[json.loads(line) for line in (RAW/'episodes.jsonl').read_text(encoding='utf-8').splitlines()]
    assert b['status']=='complete' and m['complete'] and len(rows)==420
    assert {(r['index'],r['controller']) for r in rows}=={(i,k) for i in range(84) for k in CONTROLLERS}
    assert not any(r['fallback_occurred'] for r in rows)
    assert sum(r['steps'] for r in rows)==b['actual_transitions']<=30000 and b['wall_seconds']<=3600
    assert (p['horizon'],p['particles'],p['candidates'])==(3,16,125)
    resource={'benchmark_simulator_transitions':b['actual_transitions'],'benchmark_wall_seconds':b['wall_seconds'],
              'transport_validation_simulator_transitions':runtime['api']['actual_validation_simulator_transitions'],
              'imagined_candidate_mechanical_transitions':sum(r['imagined_transitions'] for r in rows),
              'deterministic_occupancy_propagation_transitions':sum(3*r['planning_calls'] for r in rows if r['controller']=='deterministic_mpc'),
              'transport_validation_summed_request_wall_seconds':sum(r['mission_response_ms']/1000 for r in runtime['api']['concurrent_missions']),
              'environmental_prediction_calls':sum(r['environmental_prediction_calls'] for r in rows),'neural_training_updates':0}
    resource['total_non_fixture_simulator_transitions']=resource['benchmark_simulator_transitions']+resource['transport_validation_simulator_transitions']
    resource['imagined_mechanical_transitions']=resource['imagined_candidate_mechanical_transitions']+resource['deterministic_occupancy_propagation_transitions']
    assert resource['total_non_fixture_simulator_transitions']<=30000
    assert resource['benchmark_wall_seconds']+resource['transport_validation_summed_request_wall_seconds']<=3600
    assert runtime['api']['invalid_status']==422 and runtime['api']['catalog_status']==200
    assert all(r['success'] for r in runtime['api']['concurrent_missions'])
    assert browser['visual_acceptance'] is False
    paths=[RAW/'episodes.jsonl',RAW/'final_tests.xml',RAW/'final_tests.log',*sorted(RAW.glob('example_*.json'))]
    artifacts=[{'file':path.relative_to(ROOT).as_posix(),'sha256':sha256(path),'bytes':path.stat().st_size} for path in paths]
    source_paths=sorted(MODIFIED|{path.relative_to(ROOT).as_posix() for path in (ROOT/'src/rl/phase4').glob('*.py')}|
                        {'experiments/run_phase4.py','src/dashboard/operations.py','src/tests/test_phase4.py','src/tests/ui_navigation.py'})
    validation={'tests':t,'resources':resource,'historical_preservation':integrity,'artifacts':artifacts,
                'source_hashes':{path:source_hash(ROOT/path) for path in source_paths},'protocol_sha256':sha256(OUT/'protocol.json'),
                'paired_by_condition':{g:paired(rows,'risk_aware_mpc','astar',g) for g in m['conditions']},
                'runtime':runtime,'browser':browser,'benchmark_not_repeated':True,'protected_final_shift_executed':False,
                'remote_writes':0,'scientific_source_and_risk_objectives_unchanged_after_freeze':True}
    atomic(OUT/'validation.json',validation);plot(m);summary(m,resource,t,integrity,runtime)
    atomic(OUT/'state.json',{'phase':'complete_with_visual_blocker','parent_commit':'800478c','branch':'rehabilitation/phase4',
        'tests':t,'resources':resource,'decision_value_accepted':m['decision_value_accepted'],
        'operational_default':'astar','probabilistic_mpc_status':'experimental; decision-value gate FAIL',
        'training_performed':False,'visual_acceptance':False,
        'next_action':'Retain A*. Final validation/release preparation only under its separate authorization; no further training or tuning.'})
    print(json.dumps({'phase':'complete_with_visual_blocker','tests':t,'resources':resource,'decision_value_accepted':m['decision_value_accepted']}))
