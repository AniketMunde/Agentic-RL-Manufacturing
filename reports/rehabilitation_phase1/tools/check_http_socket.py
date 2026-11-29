"""Exercise the actual uvicorn server over loopback TCP, then stop it."""
from pathlib import Path
import json,os,socket,subprocess,sys,time,urllib.request,urllib.error
ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'reports/rehabilitation_phase1/evidence'
with socket.socket() as reservation:
    reservation.bind(('127.0.0.1',0));port=reservation.getsockname()[1]
base=f'http://127.0.0.1:{port}'
env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1')
records=[]
def request(path,payload=None):
    data=None if payload is None else json.dumps(payload).encode()
    req=urllib.request.Request(base+path,data=data,headers={'Content-Type':'application/json'})
    try:
        with urllib.request.urlopen(req,timeout=20) as response:
            return response.status,json.load(response)
    except urllib.error.HTTPError as error:
        return error.code,json.load(error)
with (OUT/'uvicorn_stdout.txt').open('w',encoding='utf-8') as stdout,(OUT/'uvicorn_stderr.txt').open('w',encoding='utf-8') as stderr:
    process=subprocess.Popen([sys.executable,'-B','-m','uvicorn','src.api.main:app','--host','127.0.0.1','--port',str(port)],
        cwd=ROOT,env=env,stdout=stdout,stderr=stderr,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    try:
        deadline=time.monotonic()+20
        while True:
            try:
                health=request('/health');break
            except (urllib.error.URLError,ConnectionError):
                if time.monotonic()>deadline or process.poll() is not None:raise
                time.sleep(.1)
        assert health[0]==200
        command='Move item A from Storage A to Assembly B'
        for path,payload,expected in [('/plan',{'command':command},200),
            ('/run_episode',{'command':command,'seed':0,'max_steps':200},200),
            ('/evaluate',{'episodes':0},422),
            ('/run_episode',{'command':command,'controller':'ppo'},409),
            ('/run_episode',{'command':command,'controller':'ppo','allow_fallback':True},200)]:
            status,body=request(path,payload)
            assert status==expected,(path,status,body)
            if path=='/run_episode' and status==200:
                result=body['episode_result'];assert result['success']
                assert result['final_state']['tasks'][0]['pickup']==[1,1]
                assert result['final_state']['tasks'][0]['dropoff']==[8,8]
                if payload.get('allow_fallback'):
                    assert result['controller']['requested_controller']=='ppo' and result['controller']['effective_controller']=='astar'
                    assert result['controller']['fallback_occurred']
            records.append({'path':path,'request':payload,'status':status,'response':body})
        (OUT/'http_socket_results.json').write_text(json.dumps({'transport':'actual loopback TCP / uvicorn / urllib',
            'health_status':health[0],'requests':records},indent=2),encoding='utf-8')
        print(json.dumps({'health':health[0],'requests':[{'path':r['path'],'status':r['status']} for r in records]},indent=2))
    finally:
        process.terminate()
        try:process.wait(timeout=10)
        except subprocess.TimeoutExpired:process.kill();process.wait()
