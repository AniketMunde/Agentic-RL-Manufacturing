"""One foreground owned Uvicorn process; Ctrl+C uses its graceful shutdown."""
import argparse,socket,sys,threading,time
from pathlib import Path

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--port',type=int,default=8010);parser.add_argument('--check',action='store_true');args=parser.parse_args()
    if not 1024<=args.port<=65535:parser.error('Port must be1024..65535')
    root=Path(__file__).resolve().parents[2]
    try:
        import fastapi,uvicorn,httpx,numpy,gymnasium,torch,stable_baselines3 # noqa: F401
    except ImportError as error:raise SystemExit('Python dependency missing. Install requirements.txt with this interpreter: '+str(error))
    if not (root/'frontend/dist/index.html').is_file():raise SystemExit('Frontend build missing. In frontend run: npm.cmd ci; npm.cmd run build. Node.js is needed only for installation/build.')
    with socket.socket() as sock:
        try:sock.bind(('127.0.0.1',args.port))
        except OSError:raise SystemExit(f'Port{args.port} is occupied or unavailable. Choose --port; no unrelated process was stopped.')
    if args.check:print('Dependencies, frontend build and loopback port: ready');return
    server=uvicorn.Server(uvicorn.Config('src.api.local:app',host='127.0.0.1',port=args.port,log_level='warning',timeout_graceful_shutdown=10))
    verified=threading.Event()
    def health():
        with httpx.Client(trust_env=False,timeout=.5) as client:
            for _ in range(100):
                try:
                    if client.get(f'http://127.0.0.1:{args.port}/api/health').status_code==200:
                        verified.set();print(f'Backend health verified. Open http://127.0.0.1:{args.port} — Ctrl+C shuts down this owned server.',flush=True);return
                except httpx.HTTPError:pass
                if server.should_exit:return
                time.sleep(.1)
        print('Startup failed: local API health was not ready. Check dependency/build errors above.',file=sys.stderr,flush=True);server.should_exit=True
    watcher=threading.Thread(target=health,daemon=True);watcher.start();server.run();watcher.join(timeout=1)
    if not verified.is_set():raise SystemExit(1)

if __name__=='__main__':main()
