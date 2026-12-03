"""Owned loopback server checks; no browser automation or benchmark repetition."""
import json,os,socket,subprocess,sys,time
from concurrent.futures import ThreadPoolExecutor
import httpx
from .service import ROOT,RAW,OUT
from ..combined.control import exclusive

def port():
    with socket.socket() as sock:sock.bind(('127.0.0.1',0));return sock.getsockname()[1]

def peak_memory(process):
    if os.name!='nt':return None
    import ctypes
    class Counters(ctypes.Structure):
        _fields_=[('cb',ctypes.c_ulong),('PageFaultCount',ctypes.c_ulong)]+[(k,ctypes.c_size_t) for k in ('PeakWorkingSetSize','WorkingSetSize','QuotaPeakPagedPoolUsage','QuotaPagedPoolUsage','QuotaPeakNonPagedPoolUsage','QuotaNonPagedPoolUsage','PagefileUsage','PeakPagefileUsage')]
    counters=Counters();counters.cb=ctypes.sizeof(counters);query=ctypes.windll.psapi.GetProcessMemoryInfo;query.argtypes=[ctypes.c_void_p,ctypes.POINTER(Counters),ctypes.c_ulong]
    return int(counters.PeakWorkingSetSize) if query(int(process._handle),ctypes.byref(counters),counters.cb) else None

def run():
    output={};owned=[];logs=[];flags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0
    try:
        for kind in ('api','streamlit'):
            number=port();base=f'http://127.0.0.1:{number}';path=RAW/f'{kind}_validation_server.log';handle=path.open('w',encoding='utf-8');logs.append(handle)
            args=[sys.executable,'-B','-m','uvicorn','src.api.main:app','--host','127.0.0.1','--port',str(number)] if kind=='api' else [sys.executable,'-B','-m','streamlit','run','src/dashboard/dashboard.py','--server.address','127.0.0.1','--server.port',str(number),'--server.headless','true','--browser.gatherUsageStats','false']
            started=time.perf_counter();process=subprocess.Popen(args,cwd=ROOT,stdout=handle,stderr=subprocess.STDOUT,creationflags=flags);owned.append(process)
            health='/health' if kind=='api' else '/_stcore/health'
            client=httpx.Client(base_url=base,trust_env=False,timeout=30)
            try:
                while True:
                    if process.poll() is not None:raise RuntimeError('Owned validation server exited unexpectedly')
                    try:
                        if client.get(health,timeout=.5).status_code==200:break
                    except httpx.HTTPError:pass
                    if time.perf_counter()-started>30:raise RuntimeError('Owned validation server startup timeout')
                    time.sleep(.1)
                record={'health_ready_wall_seconds':time.perf_counter()-started,'scope':'Local process startup to HTTP health ready; not browser page-load timing'}
                if kind=='api':
                    latencies=[]
                    for _ in range(10):
                        tic=time.perf_counter();response=client.get('/health');assert response.status_code==200;latencies.append((time.perf_counter()-tic)*1000)
                    def mission(name):
                        tic=time.perf_counter();response=client.post('/planning/run',json={'scenario_index':0,'controller':name});assert response.status_code==200
                        value=response.json();assert value['planning']['requested_controller']==value['planning']['effective_controller']==name and not value['planning']['fallback_occurred']
                        if value['planning']['decisions']:assert value['planning']['decisions'][0]['selected_action']==value['episode_result']['trajectory'][0]['action']
                        return {'controller':name,'success':value['episode_result']['success'],'steps':value['episode_result']['steps'],'collisions':value['episode_result']['collisions'],'mission_response_ms':(time.perf_counter()-tic)*1000}
                    with ThreadPoolExecutor(max_workers=2) as pool:record['concurrent_missions']=list(pool.map(mission,['risk_neutral_mpc','risk_aware_mpc']))
                    record['invalid_status']=client.post('/planning/run',json={'scenario_index':999,'controller':'astar'}).status_code;assert record['invalid_status']==422
                    record['health_latency_ms']=latencies;record['actual_validation_simulator_transitions']=sum(r['steps'] for r in record['concurrent_missions'])
                    record['catalog_status']=client.get('/planning/catalog').status_code;assert record['catalog_status']==200
                else:
                    record['root_status']=client.get('/').status_code;assert record['root_status']==200
                    record['visual_verification']=False
                record['owned_process_peak_bytes']=peak_memory(process);output[kind]=record
            finally:client.close()
        exclusive(OUT/'runtime_validation.json',output)
        print(json.dumps({'runtime_validation':'PASS','api_startup_seconds':round(output['api']['health_ready_wall_seconds'],3),'streamlit_startup_seconds':round(output['streamlit']['health_ready_wall_seconds'],3),'validation_transitions':output['api']['actual_validation_simulator_transitions']}))
    finally:
        for process in owned:
            if process.poll() is None:process.terminate();process.wait(timeout=10)
        for handle in logs:handle.close()

if __name__=='__main__':run()
